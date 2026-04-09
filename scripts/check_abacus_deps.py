import ast
import sys
import os
import glob
from pathlib import Path
from typing import Dict, Set, Any, List, Optional

# Base path for the library source code
# This script is located in toolbox/ABACUS/scripts/
current_dir = Path(__file__).parent.absolute()
# deps are in toolbox/ABACUS/deps/
deps_path = current_dir.parent / "deps" / "abacus-agent-tools" / "src"

class LibraryFunctionInfo:
    def __init__(self, name: str, file_path: Path):
        self.name = name
        self.file_path = file_path
        self.args: Set[str] = set()
        self.required_args: Set[str] = set()
        self.has_varargs = False
        self.has_kwargs = False
        self.return_keys: Set[str] = set()
        self.arg_types: Dict[str, str] = {} # arg_name -> type_name
        self.calls: List[str] = [] # Names of other library functions called
        self.updates_from: List[str] = [] # Names of functions whose return values are merged

class LibraryVisitor(ast.NodeVisitor):
    def __init__(self, file_path: Path):
        self.file_path = file_path
        self.functions: Dict[str, LibraryFunctionInfo] = {}
        self.current_func_info: Optional[LibraryFunctionInfo] = None
        self.dict_vars: Dict[str, Set[str]] = {} # var_name -> set of keys (if literal)
        self.var_sources: Dict[str, str] = {} # var_name -> func_name (if assigned from call)

    def visit_FunctionDef(self, node):
        func_info = LibraryFunctionInfo(node.name, self.file_path)
        self.current_func_info = func_info
        self.dict_vars = {}
        self.var_sources = {}
        
        # 1. Parse Arguments
        args = node.args
        pos_args = [a.arg for a in args.args]
        kwonly_args = [a.arg for a in args.kwonlyargs]
        
        # Annotations
        for a in args.args + args.kwonlyargs:
            if a.annotation:
                # Simple extraction of type name
                type_name = self._get_annotation_name(a.annotation)
                if type_name:
                    func_info.arg_types[a.arg] = type_name

        # Required args logic
        num_defaults = len(args.defaults)
        num_required = len(pos_args) - num_defaults
        required_pos = pos_args[:num_required]
        
        required_kwonly = []
        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
            if default is None:
                required_kwonly.append(arg.arg)
        
        func_info.required_args = set(required_pos + required_kwonly)
        func_info.args = set(pos_args + kwonly_args)
        func_info.has_varargs = args.vararg is not None
        func_info.has_kwargs = args.kwarg is not None

        # Visit body to track variables and returns
        self.generic_visit(node)

        self.functions[node.name] = func_info
        self.current_func_info = None

    def visit_Assign(self, node):
        if not self.current_func_info:
            return

        # Track assignments
        # 1. Dict literal assignment: var = {'a': 1}
        if isinstance(node.value, ast.Dict):
            keys = set()
            for key in node.value.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    keys.add(key.value)
                elif isinstance(key, ast.Str):
                    keys.add(key.s)
            
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self.dict_vars[target.id] = keys

        # 2. Function call assignment: var = func(...)
        elif isinstance(node.value, ast.Call):
            func_name = self._get_func_name(node.value.func)
            if func_name:
                self.current_func_info.calls.append(func_name)
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.var_sources[target.id] = func_name
                        # If it's a call to plot_dos_pdos, we know it returns a list of files
                        # But for dict tracking, we care about dicts.
        
        # 3. List indexing or result from list: fig_paths[0]
        elif isinstance(node.value, ast.Subscript):
            if isinstance(node.value.value, ast.Name) and node.value.value.id in self.var_sources:
                source = self.var_sources[node.value.value.id]
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.var_sources[target.id] = f"{source}_item"

    def visit_Call(self, node):
        if not self.current_func_info:
            return

        # Handle var.update(...)
        if isinstance(node.func, ast.Attribute) and node.func.attr == 'update':
            if isinstance(node.func.value, ast.Name):
                target_var = node.func.value.id
                if target_var in self.dict_vars: # We are updating a tracked dict
                    if node.args:
                        arg = node.args[0]
                        # update(other_var)
                        if isinstance(arg, ast.Name) and arg.id in self.var_sources:
                            source_func = self.var_sources[arg.id]
                            self.current_func_info.updates_from.append(source_func)
                        # update(func(...))
                        elif isinstance(arg, ast.Call):
                            func_name = self._get_func_name(arg.func)
                            if func_name:
                                self.current_func_info.calls.append(func_name)
                                self.current_func_info.updates_from.append(func_name)
                                
                                # Special case for collect_metrics
                                if func_name == 'collect_metrics':
                                    self._handle_collect_metrics(arg)
        
        # Handle manual dict entry: return_dict['dos_fig_path'] = fig_paths[0]
        if isinstance(node.func, ast.Attribute) and node.func.attr == '__setitem__':
             pass # Handled by visit_Subscript if we used that, but __setitem__ is call
        
    def visit_Subscript(self, node):
        # This handles: var['key'] = value
        pass

    def visit_Assign(self, node):
        # Re-implementing to handle return_dict['key'] = ...
        if not self.current_func_info: return
        
        # 1. Target is a Name
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            # Literal dict
            if isinstance(node.value, ast.Dict):
                keys = set()
                for key in node.value.keys:
                    if isinstance(key, (ast.Constant, ast.Str)):
                        keys.add(key.value if isinstance(key, ast.Constant) else key.s)
                self.dict_vars[target_name] = keys
            # Call
            elif isinstance(node.value, ast.Call):
                func_name = self._get_func_name(node.value.func)
                if func_name:
                    self.var_sources[target_name] = func_name
                    self.current_func_info.calls.append(func_name)
        
        # 2. Target is a Subscript: return_dict['key'] = ...
        elif len(node.targets) == 1 and isinstance(node.targets[0], ast.Subscript):
            target = node.targets[0]
            if isinstance(target.value, ast.Name) and target.value.id in self.dict_vars:
                if isinstance(target.slice, (ast.Constant, ast.Str)):
                    key = target.slice.value if isinstance(target.slice, ast.Constant) else target.slice.s
                    self.dict_vars[target.value.id].add(key)
        
        self.generic_visit(node)

    def visit_Return(self, node):
        if not self.current_func_info or not node.value:
            return

        # return {...}
        if isinstance(node.value, ast.Dict):
            for key in node.value.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    self.current_func_info.return_keys.add(key.value)
                elif isinstance(key, ast.Str):
                    self.current_func_info.return_keys.add(key.s)
        
        # return var
        elif isinstance(node.value, ast.Name):
            var_name = node.value.id
            if var_name in self.dict_vars:
                self.current_func_info.return_keys.update(self.dict_vars[var_name])
            if var_name in self.var_sources:
                 self.current_func_info.updates_from.append(self.var_sources[var_name])

    def _handle_collect_metrics(self, call_node):
        # collect_metrics(path, metrics_names=['a', 'b'])
        # Find metrics_names arg
        metrics = []
        # Check keywords
        for kw in call_node.keywords:
            if kw.arg == 'metrics_names':
                if isinstance(kw.value, ast.List):
                    metrics = self._extract_list_str(kw.value)
        
        # Check positional (2nd arg)
        if not metrics and len(call_node.args) >= 2:
            if isinstance(call_node.args[1], ast.List):
                metrics = self._extract_list_str(call_node.args[1])
        
        if metrics:
            self.current_func_info.return_keys.update(metrics)

    def _extract_list_str(self, list_node):
        res = []
        for elt in list_node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                res.append(elt.value)
            elif isinstance(elt, ast.Str):
                res.append(elt.s)
        return res

    def _get_annotation_name(self, node) -> Optional[str]:
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            return node.attr
        elif isinstance(node, ast.Subscript):
            # Handle List[str], Dict[str, Any] etc.
            if isinstance(node.value, ast.Name):
                return node.value.id 
        return None
    
    def _get_func_name(self, node):
        if isinstance(node, ast.Name):
            return node.id
        return None

class ToolVisitor(ast.NodeVisitor):
    def __init__(self, imported_funcs: Dict[str, tuple], library_funcs: Dict[str, LibraryFunctionInfo]):
        self.imported_funcs = imported_funcs # alias -> (module, original_name)
        self.library_funcs = library_funcs # original_name -> LibraryFunctionInfo
        self.errors = []
        self.warnings = []
        # Track variable assignments from library calls: var_name -> func_name
        self.var_sources: Dict[str, str] = {} 
        self.current_function = None

    def visit_FunctionDef(self, node):
        self.current_function = node.name
        self.generic_visit(node)
        self.current_function = None

    def visit_Assign(self, node):
        # Handle: result = func(...)
        if isinstance(node.value, ast.Call):
            func_name = self._get_func_name(node.value.func)
            if func_name and func_name in self.imported_funcs:
                _, original_name = self.imported_funcs[func_name]
                # If assigned to a simple name
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.var_sources[target.id] = original_name
        
        self.generic_visit(node)

    def visit_Call(self, node):
        # Check calls to library functions
        func_name = self._get_func_name(node.func)
        if func_name and func_name in self.imported_funcs:
            self._verify_call(node, func_name)
        
        # Check .get() calls on result variables
        # e.g. result.get('key')
        if isinstance(node.func, ast.Attribute) and node.func.attr == 'get':
            if isinstance(node.func.value, ast.Name) and node.func.value.id in self.var_sources:
                if node.args and isinstance(node.args[0], (ast.Constant, ast.Str)):
                    key = node.args[0].value if isinstance(node.args[0], ast.Constant) else node.args[0].s
                    self._verify_return_usage(node.func.value.id, key, node.lineno)
        
        self.generic_visit(node)

    def visit_Subscript(self, node):
        # Check result['key']
        if isinstance(node.value, ast.Name) and node.value.id in self.var_sources:
            if isinstance(node.slice, (ast.Constant, ast.Str)): # Python 3.9+ for Constant
                 key = node.slice.value if isinstance(node.slice, ast.Constant) else node.slice.s
                 self._verify_return_usage(node.value.id, key, node.lineno)
            # Python < 3.9 Index wrapper
            elif isinstance(node.slice, ast.Index) and isinstance(node.slice.value, (ast.Constant, ast.Str)):
                 val = node.slice.value
                 key = val.value if isinstance(val, ast.Constant) else val.s
                 self._verify_return_usage(node.value.id, key, node.lineno)
        
        self.generic_visit(node)

    def _get_func_name(self, node):
        if isinstance(node, ast.Name):
            return node.id
        return None

    def _verify_call(self, node, alias_name):
        _, original_name = self.imported_funcs[alias_name]
        if original_name not in self.library_funcs:
            # We might have failed to find it in library scan (maybe imported from __init__?)
            # self.warnings.append(f"Line {node.lineno}: Function definition for '{original_name}' not found in library scan.")
            return

        lib_info = self.library_funcs[original_name]
        
        # 1. Check Arguments
        provided_args = set()
        for kw in node.keywords:
            provided_args.add(kw.arg)
            # Type check for literals
            if kw.arg in lib_info.arg_types:
                expected_type = lib_info.arg_types[kw.arg]
                if isinstance(kw.value, ast.Constant):
                    val = kw.value.value
                    if expected_type == 'int' and not isinstance(val, int):
                        self.errors.append(f"Line {node.lineno}: Argument '{kw.arg}' expected {expected_type}, got {type(val).__name__}")
                    elif expected_type == 'str' and not isinstance(val, str):
                        self.errors.append(f"Line {node.lineno}: Argument '{kw.arg}' expected {expected_type}, got {type(val).__name__}")
                    # Add more basic types if needed

        if not lib_info.has_kwargs:
            unknown = provided_args - lib_info.args
            if unknown:
                self.errors.append(f"Line {node.lineno}: Unknown arguments for {original_name}: {unknown}")

        # Check required
        # Heuristic: count positional args
        num_pos = len(node.args)
        missing = [arg for arg in lib_info.required_args if arg not in provided_args]
        
        if len(missing) > num_pos:
             self.warnings.append(f"Line {node.lineno}: Potentially missing required arguments for {original_name}. Missing keywords: {missing}")

    def _verify_return_usage(self, var_name, key, lineno):
        func_name = self.var_sources[var_name]
        if func_name not in self.library_funcs:
            return
            
        lib_info = self.library_funcs[func_name]
        if not lib_info.return_keys:
            return # Couldn't extract keys from library, skip check

        # Common keys that might be implicit or error related
        ignored_keys = {'message', 'warning'}
        
        if key not in lib_info.return_keys and key not in ignored_keys:
            self.errors.append(f"Line {lineno}: accessing key '{key}' from result of '{func_name}', but it was not found in identified return keys: {lib_info.return_keys}")


def scan_library():
    """Scan all python files in deps_path to build a function registry."""
    library_funcs = {}
    for root, dirs, files in os.walk(deps_path):
        for file in files:
            if file.endswith(".py"):
                path = Path(root) / file
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        tree = ast.parse(f.read(), filename=str(path))
                    visitor = LibraryVisitor(path)
                    visitor.visit(tree)
                    for name, info in visitor.functions.items():
                        # Conflict resolution: if same name, we overwrite. 
                        # In real world, we should namespace. But tools import unique names mostly.
                        library_funcs[name] = info
                except Exception as e:
                    print(f"Error parsing library file {path}: {e}")
    
    # Resolve updates (propagate keys)
    # Simple fixed-point iteration
    changed = True
    while changed:
        changed = False
        for name, info in library_funcs.items():
            for source_name in info.updates_from:
                if source_name in library_funcs:
                    source_keys = library_funcs[source_name].return_keys
                    if not source_keys.issubset(info.return_keys):
                        info.return_keys.update(source_keys)
                        changed = True
    
    return library_funcs

def get_imports(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=file_path)
    
    imported = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module and node.module.startswith("abacusagent"):
                for alias in node.names:
                    local_name = alias.asname if alias.asname else alias.name
                    imported[local_name] = (node.module, alias.name)
    return imported

def check_file(file_path, library_funcs):
    print(f"Checking {file_path.name}...")
    imports = get_imports(file_path)
    if not imports:
        return

    with open(file_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=file_path)

    visitor = ToolVisitor(imports, library_funcs)
    visitor.visit(tree)

    if not visitor.errors and not visitor.warnings:
        print(f"  [OK] No issues found.")
    else:
        for err in visitor.errors:
            print(f"  [ERROR] {err}")
        for warn in visitor.warnings:
            print(f"  [WARNING] {warn}")

def main():
    print("Scanning library definitions...")
    library_funcs = scan_library()
    print(f"Loaded {len(library_funcs)} functions from library.")
    
    target_dir = current_dir.parent
    files = list(target_dir.glob("abacus_*.py"))
    files.sort()
    
    print("-" * 50)
    for file_path in files:
        check_file(file_path, library_funcs)
        print("-" * 50)

if __name__ == "__main__":
    main()
