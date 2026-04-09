import os
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Optional
from ase.io import read

def _plot_single_curve(x, y, xlabel, ylabel, title, 
                      save_path: Optional[str] = None, 
                      ax: Optional[plt.Axes] = None,
                      color='b', label=None, 
                      threshold: Optional[float] = None, 
                      yscale='linear'):
    """
    Helper function to plot a single curve.
    
    Args:
        x, y: Data points.
        xlabel, ylabel, title: Labels and title.
        save_path: If provided, saves the plot to this path (PNG).
        ax: If provided, plots on this matplotlib Axes object (for combined PDF).
        color: Line color.
        label: Legend label.
        threshold: Optional threshold value to plot as a horizontal line.
        yscale: 'linear' or 'log'.
    """
    # 1. Plot on the provided axes (for combined PDF)
    if ax:
        ax.plot(x, y, 'o-', color=color, label=label, linewidth=1.5, markersize=4 if len(x) < 50 else 2)
        if threshold is not None:
            ax.axhline(y=threshold, color='r', linestyle='--', label=f'Threshold ({threshold})')
        ax.set_ylabel(ylabel)
        if xlabel:
            ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_yscale(yscale)
        ax.legend(loc='upper right', frameon=True)
        ax.tick_params(direction='in')

    # 2. Create a separate figure and save (for individual PNG)
    if save_path:
        plt.figure(figsize=(8, 6))
        plt.plot(x, y, 'o-', color=color, label=label, linewidth=1.5, markersize=4 if len(x) < 50 else 2)
        if threshold is not None:
            plt.axhline(y=threshold, color='r', linestyle='--', label=f'Threshold ({threshold})')
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.yscale(yscale)
        plt.legend()
        try:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"Warning: Failed to save plot to {save_path}: {e}")
        finally:
            plt.close()

def plot_relax_results(output_dir: str, 
                      energies: List[float],
                      max_forces: List[float],
                      max_stresses: Optional[List[float]] = None,
                      force_thr: float = 0.01, 
                      stress_thr: Optional[float] = None):
    """
    Generate plots for ABACUS relaxation results.
    
    Args:
        output_dir: Directory to save the plots.
        energies: List of energy (eV) for each step.
        max_forces: List of max force (eV/Angstrom) for each step.
        max_stresses: List of max stress (kbar) for each step (optional).
        force_thr: Force convergence threshold (eV/Angstrom).
        stress_thr: Stress convergence threshold (kbar).
    """
    if not energies:
        print("Warning: No energy data provided for plotting.")
        return
        
    steps = range(1, len(energies) + 1)
    
    # Initialize combined figure for PDF
    # Determine number of subplots
    has_stress = max_stresses and len(max_stresses) == len(steps) and any(abs(s) > 1e-6 for s in max_stresses)
    n_plots = 3 if has_stress else 2
    
    fig, axs = plt.subplots(n_plots, 1, figsize=(8, 6 * n_plots), sharex=True)
    if n_plots == 1:
        axs = [axs]
    
    # 1. Energy Plot
    _plot_single_curve(
        x=steps, y=energies,
        xlabel='Step' if n_plots == 1 else '',
        ylabel='Energy (eV)',
        title='Energy vs Step',
        save_path=os.path.join(output_dir, 'energy_curve.png'),
        ax=axs[0],
        color='b',
        label='Energy'
    )
    
    # 2. Max Force Plot
    if max_forces and len(max_forces) == len(steps):
        _plot_single_curve(
            x=steps, y=max_forces,
            xlabel='Step' if not has_stress else '',
            ylabel='Max Force (eV/Å)',
            title='Max Force vs Step',
            save_path=os.path.join(output_dir, 'force_curve.png'),
            ax=axs[1],
            color='orange',
            label='Max Force',
            threshold=force_thr,
            yscale='log'
        )
    elif max_forces:
        print(f"Warning: Length of max_forces ({len(max_forces)}) does not match energies ({len(energies)}). Skipping force plot.")
        
    # 3. Max Stress Plot (if available)
    if has_stress:
        _plot_single_curve(
            x=steps, y=max_stresses,
            xlabel='Step',
            ylabel='Max Stress (kbar)',
            title='Max Stress vs Step',
            save_path=os.path.join(output_dir, 'stress_curve.png'),
            ax=axs[2],
            color='green',
            label='Max Stress',
            threshold=stress_thr,
            yscale='log'
        )
    
    # Save combined PDF
    plt.tight_layout()
    pdf_path = os.path.join(output_dir, 'relax_results.pdf')
    try:
        fig.savefig(pdf_path, bbox_inches='tight')
        print(f"Relaxation plots saved to PDF: {pdf_path}")
    except Exception as e:
        print(f"Error saving relaxation PDF: {e}")
    finally:
        plt.close(fig)

def plot_md_results(traj_file: str, output_dir: str, dt: float = 1.0, dump_freq: int = 1):
    """
    Generate plots for ABACUS MD results from ASE trajectory.

    Args:
        traj_file: Path to the ASE trajectory file.
        output_dir: Directory to save the plots.
        dt: Time step in fs.
        dump_freq: Dump frequency (steps per frame).
    """
    if read is None:
        print("Error: ase module not found. Cannot read trajectory file.")
        return

    try:
        # Read all frames
        traj = read(traj_file, index=':')
    except Exception as e:
        print(f"Error reading trajectory file {traj_file}: {e}")
        return

    if not traj:
        print("Warning: Trajectory is empty.")
        return

    n_frames = len(traj)
    # Calculate time for each frame
    times = np.arange(n_frames) * dump_freq * dt  # time in fs

    # Decide time unit
    time_unit = 'fs'
    if times[-1] >= 1000:
        time_unit = 'ps'
        times = times / 1000.0

    # Extract data
    try:
        epot = [atoms.get_potential_energy() for atoms in traj]
        ekin = [atoms.get_kinetic_energy() for atoms in traj]
        # Total energy = Kinetic + Potential
        etot = [e + k for e, k in zip(epot, ekin)]
        temp = [atoms.get_temperature() for atoms in traj]
    except Exception as e:
        print(f"Error extracting properties from trajectory: {e}")
        return

    # Plotting
    # Create a figure with 4 subplots
    fig, axs = plt.subplots(4, 1, figsize=(10, 16), sharex=True)
    
    # 1. Total Energy
    _plot_single_curve(
        x=times, y=etot,
        xlabel='',
        ylabel='Total Energy (eV)',
        title=f'MD Simulation Analysis (dt={dt} fs)',
        save_path=os.path.join(output_dir, 'md_etot.png'),
        ax=axs[0],
        color='k',
        label='Total Energy'
    )

    # 2. Potential Energy
    _plot_single_curve(
        x=times, y=epot,
        xlabel='',
        ylabel='Potential Energy (eV)',
        title='Potential Energy',
        save_path=os.path.join(output_dir, 'md_epot.png'),
        ax=axs[1],
        color='b',
        label='Potential Energy'
    )

    # 3. Kinetic Energy
    _plot_single_curve(
        x=times, y=ekin,
        xlabel='',
        ylabel='Kinetic Energy (eV)',
        title='Kinetic Energy',
        save_path=os.path.join(output_dir, 'md_ekin.png'),
        ax=axs[2],
        color='g',
        label='Kinetic Energy'
    )

    # 4. Temperature
    _plot_single_curve(
        x=times, y=temp,
        xlabel=f'Time ({time_unit})',
        ylabel='Temperature (K)',
        title='Temperature',
        save_path=os.path.join(output_dir, 'md_temperature.png'),
        ax=axs[3],
        color='r',
        label='Temperature'
    )

    plt.tight_layout()
    
    # Save combined PDF
    pdf_path = os.path.join(output_dir, 'md_properties.pdf')
    
    try:
        plt.savefig(pdf_path, bbox_inches='tight')
        print(f"MD combined plots saved to PDF: {pdf_path}")
    except Exception as e:
        print(f"Error saving MD plots: {e}")
    finally:
        plt.close()

if __name__ == "__main__":
    pass
