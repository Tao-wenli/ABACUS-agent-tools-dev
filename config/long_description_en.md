# ADAM Agent for ABACUS

The ADAM Agent for ABACUS (i.e., ABACUS Agent) is a scientific computing AI agent developed based on the ATP protocol. It embodies the philosophy of "enabling AI to autonomously conduct materials computational simulation research driven by natural language, advancing the intelligence and automation of materials simulation, and growing together with the ABACUS open-source community." Its core computational engine is the Chinese open-source first-principles software ABACUS, and it relies on the Chinese open-source electronic structure calculation module [PyATB](https://github.com/pyatb/pyatb), the ABACUS open-source agent tool repository [ABACUS-agent-tools](https://github.com/deepmodeling/ABACUS-agent-tools/tree/develop), and other scientific computing Python packages.

The following is the usage documentation for the ABACUS agent, which can help you better use ABACUS to complete calculation tasks.

# Introduction to ABACUS

**ABACUS (Atomic-orbital Based Ab-initio Computation at UStc. Chinese Name: 原子算筹)** is a **Chinese open-source** first-principles software primarily focused on DFT computations. It is led by Prof. Lixin He (University of Science and Technology of China), Researcher Xinguo Ren (Institute of Physics, Chinese Academy of Sciences), and Researcher Mohan Chen (Peking University), with fully independent intellectual property rights. Its principal developers come from the University of Science and Technology of China, the Institute of Physics (Chinese Academy of Sciences), Peking University, the Beijing Institute for General Artificial Intelligence, and the Artificial Intelligence Institute of the Hefei Comprehensive National Science Center.

ABACUS specializes in computational modeling of condensed-matter materials. By solving the Kohn-Sham equations, it obtains the ground-state charge-density distribution and subsequently computes diverse physical properties of target materials. The software supports calculations using plane-wave basis sets or numerical atomic-orbital basis sets, and supports LDA, GGA, meta-GGA, and hybrid functionals; hybrid-functional calculations can be significantly accelerated via the Resolution-of-Identity (RI) method.

In 2024, ABACUS continued to iterate and upgrade, releasing versions 3.8, 3.9, and the first long-term support version 3.10-LTS. Accompanied by a series of minor version updates, its stability and computational efficiency have significantly improved. Currently, a complete material property calculation platform has been formed around the ABACUS software, covering the calculation of various physical properties such as acoustics, optics, electricity, and magnetism. More importantly, the platform has added multiple core modules, which not only expanded the adaptation capabilities for new hardware such as GPU and DCU but also introduced a variety of cutting-edge electronic structure algorithms, providing more methodological support for material calculations.

In the future, ABACUS will continue to uphold the concepts of open source, collaboration, and AI-driven development, promoting the continuous evolution of electronic structure calculation methods, becoming a bridge connecting quantum precision and AI efficiency, and providing solid support for global materials and molecular simulation research.

# Key References for ABACUS

- [ABACUS Official Website](http://abacus.ustc.edu.cn/)
- [ABACUS Official Documentation](https://abacus.deepmodeling.com/en/stable/index.html)
- [ABACUS Chinese Documentation](https://mcresearch.github.io/abacus-user-guide/)
- [ABACUS GitHub Repository](https://github.com/deepmodeling/abacus-develop)
- [ABACUS Gitee Repository](https://gitee.com/deepmodeling/abacus-develop)

# Related Papers of ABACUS

Here the Chinese version is the WeChat posts' link , the English version is the research papers' link.

- [ABACUS: An electronic structure analysis package for the AI era](https://www.nature.com/articles/s41524-023-01023-5)
- [Investigating CO adsorption on Cu(111) and Rh(111) surfaces using machine learning exchange-correlation functionals](https://iopscience.iop.org/article/10.1088/3050-287X/ae21fa)
- [Giant Reversible Piezoelectricity from Symmetry-Governed Stochastic Dipole Hopping](https://journals.aps.org/prl/abstract/10.1103/vxdj-zpy3)
- [Generalized Neumann’s Principle as a Unified Framework for Fractional Quantum and Conventional Ferroelectricity](https://doi.org/10.1103/trhd-kxm1)
- [Tailoring Altermagnetic Spin Splitting via Strain-Induced Symmetry Reconstruction in CrSb Thin Films](https://doi.org/10.1002/adma.202515712)
- [All Papers About ABACUS](http://www2.coe.pku.edu.cn/subpaget.asp?id=764)

# Currently Supported Computation Capabilities

## Structure Modeling

1. Support executing calculation tasks using user-uploaded structure files. Supported structure formats include CIF, VASP/POSCAR, ABACUS/STRU, etc.
2. Support retrieving and downloading crystal structures from the Materials Project crystal database.
3. Support ab initio construction of crystal/molecular/molecular crystal structures based on scientific computing Python libraries.
4. Support construction of surface/surface adsorption/heterojunction structures based on scientific computing Python libraries, and support identifying different surface adsorption sites.

## Input Preparation

1. Autonomously identify the structure type and characteristics used for ABACUS calculations, and recommend suitable ABACUS calculation parameters based on the identification results.
2. Based on the target structure, recommended ABACUS calculation parameters, and user requirements, prepare ABACUS calculation input files, including the input file INPUT, structure file STRU, pseudopotentials and orbital files recommended for each element, etc.

## Property Calculation and Result Analysis

1. Single Point Energy Calculation (SCF): Calculate energy, atomic forces, and lattice stress.
2. Structure Optimization Calculation: Including atomic structure optimization and lattice structure optimization to obtain the optimal system structure.
3. Molecular Dynamics Simulation: Support NVE, NVT, NPT, Langevin, and other ensembles.
4. Electronic Structure Calculation: Band structure, Density of States (DOS) (including Projected Density of States (PDOS)).
5. Elastic Constant Calculation: Calculate the elastic constant tensor and bulk modulus of the material.
6. Equation of State (EOS) Calculation: Obtain the equation of state of the material by fitting energies at different volumes.
7. Phonon Spectrum Calculation: Calculate phonon dispersion relations and density of states.
8. Vibration Analysis: Calculate the vibrational frequencies and modes of molecules or materials, and perform thermodynamic property calculations.
9. Electronic Property Calculation: Including calculation of electron localization function (ELF), charge density difference, spin density, and other electronic properties.
10. Bader Charge Analysis: Calculate the charge distribution of atoms.
11. Work Function Calculation: Calculate the work function of the surface.
12. Vacancy Formation Energy Calculation: Calculate the formation energy of introducing holes into the material.

Each property calculation tool comes with calculation result analysis and visualization functions. At the same time, it saves the input files (INPUT, STRU, etc.) and output files (abacus.log, OUT.ABACUS/STRU_ION_D, OUT.ABACUS/STRU_NOW.cif, OUT.ABACUS/running_*.log, etc.) used for calculation for users to view and download.

# Changelog

- 1.1.10: Added abacus_basic_stru_editor tool to directly edit STRU file fix, mag information, and enhanced the structure atom selection tool. Added results plotting for Relax/MD tasks.
- 1.1.9: Added TiC-Ni heterojunction charge density difference calculation case.
- 1.1.8: Improved knowledge base calling initiative, strengthened structure identification tool, updated abacus-agent-tools to 0.2.5.
- 1.1.7: Improved existing functions and enhanced chain of thought, no longer explicitly calling the lattice axis transformation tool.
- 1.1.6: Improved path registration and retrieval, front-end visualization improvements, and a series of optimizations.
- 1.1.5: Refactored structure modeling module, added structure file reading tool, improved structure modeling and identification, strengthened surface adsorption structure construction.
- 1.1.4: Synced abacus-agent-tools to 0.2.4, updated image to 1.0.4, and updated knowledge base.
- 1.1.3: Further front-end presentation optimization, bug fixes, and structure identification enhancement.
- 1.1.2: Improved Mermaid rendering, improved structure reading function, added cobalt oxide surface case.
- 1.1.1: Improved task list continuous maintenance mechanism, enhanced structure identification tool, improved and added some cases.
- 1.1.0: Refactored front-end presentation mode and chain of thought, and relaxed kspacing for elastic constant calculation.
- 1.0.10: Improved input/output path management.
- 1.0.9: Added structure identification tool, improved structure reading, strengthened output information of all tools, and carefully polished the agent workflow. Created work function, antiferromagnetic system, and other calculation cases.
- 1.0.8: Code refactoring and backend SIF update, more function support.
- 1.0.7: Code refactoring, attempted to implement agile calling of ABACUS-agent-tools and failed.
- 1.0.6: Improved hybrid functional calculation function and cases, initial code refactoring, fixed some bugs.
- 1.0.5: Added defect modeling tool, split surface modeling and vacuum layer rotation functions.
- 1.0.4: Synced ABACUS-agent-tools to v0.2.1. Improved structure modeling function, added a large number of cases to cover supported function scenarios.
- 1.0.3: Improved tool grading, improved elastic resource scheduling, improved cases.
- 1.0.2: Improved band calculation and DOS calculation functions, standardized the calling mode of backend ABACUS-agent-tools, and graded the tools.
- 1.0.1: Added ASE-based simple structure modeling, added knowledge base, improved basic documentation.
- 1.1.x: [LTS] Continuous maintenance and new function addition.
- 1.2.0: [developing] ASE-ABACUS related functions and transition state calculation addition.
- 1.3.0: [develop] Comprehensive optimization of agent toolbox based on aiida-abacus.
