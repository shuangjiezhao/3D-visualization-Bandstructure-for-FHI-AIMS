import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox

# High-symmetry points in units of the reciprocal lattice vectors.
# K = (1/3, 1/3) holds for hexagonal cells with 120 degrees between a1 and a2.
# With 60 degrees between a1 and a2, K is at (1/3, 2/3) instead.
CENTERS = {
    "G": (0.0, 0.0, 0.0),
    "K": (1/3, 1/3, 0.0),
    "M": (0.5, 0.0, 0.0),
}

# FHI-aims prints k-points with about 7 decimals, so closer lines are the same line
SAME_LINE = 1e-6

def remove_duplicate_lines(x_positions, tolerance=SAME_LINE):
    """Remove duplicate x positions within tolerance."""
    unique_positions = []
    for x in x_positions:
        is_duplicate = False
        for ux in unique_positions:
            if abs(x - ux) < tolerance:
                is_duplicate = True
                break
        if not is_duplicate:
            unique_positions.append(x)
    return np.sort(unique_positions)

def line_positions(center_point, sparse_x_range, sparse_density, cone_x_range, cone_density):
    """Return the x positions of the sparse and the dense lines."""
    cx = CENTERS[center_point][0]
    sparse_x_min, sparse_x_max = map(float, sparse_x_range.split(","))
    cone_x_min, cone_x_max = map(float, cone_x_range.split(","))
    
    if not min(cone_x_min, cone_x_max) - SAME_LINE <= cx <= max(cone_x_min, cone_x_max) + SAME_LINE:
        raise ValueError(f"The cone X range {cone_x_min} to {cone_x_max} does not contain "
                         f"{center_point} (x = {cx:.4f}).")
    
    sparse_x = np.linspace(sparse_x_min, sparse_x_max, sparse_density)
    cone_x = np.linspace(cone_x_min, cone_x_max, cone_density)
    
    # Move the closest dense line onto the center point, and avoid a second line next to it
    cone_x[np.argmin(np.abs(cone_x - cx))] = cx
    sparse_x[np.abs(sparse_x - cx) < SAME_LINE] = cx
    return sparse_x, cone_x

def fit_line_to_center(center_point, y_range, points_per_line):
    """Adjust the sampling along y so that the center point itself is calculated.

    The band edges sit exactly at the center point. If the points of the line step
    over it, a Dirac cone seems to have a gap.

    Returns y_start, y_end, points_per_line and a note on what was changed ("" if nothing).
    """
    cy = CENTERS[center_point][1]
    y_start, y_end = map(float, y_range.split(","))
    if points_per_line < 2 or y_start == y_end:
        raise ValueError("Each line needs at least 2 points and a Y range that is not zero.")
    
    if not min(y_start, y_end) - SAME_LINE <= cy <= max(y_start, y_end) + SAME_LINE:
        return y_start, y_end, points_per_line, (
            f"WARNING: the Y range does not contain {center_point} (y = {cy:.4f})")
    
    def offset(n_points):
        y = np.linspace(y_start, y_end, n_points)
        return cy - y[np.argmin(np.abs(y - cy))]
    
    # A few more points are often enough
    for n_points in range(points_per_line, points_per_line + max(5, points_per_line // 10) + 1):
        if abs(offset(n_points)) < 1e-9:
            note = ""
            if n_points != points_per_line:
                note = f"Points per line changed from {points_per_line} to {n_points} to include {center_point}"
            return y_start, y_end, n_points, note
    
    # Otherwise move the whole range by less than half a step
    shift = offset(points_per_line)
    return y_start + shift, y_end + shift, points_per_line, (
        f"Y range moved by {shift:+.6f} to include {center_point}")

def generate_band_lines(center_point, sparse_x_range, sparse_density, 
                       cone_x_range, cone_density, y_range, 
                       points_per_line, output_file):
    """Generate FHI-aims output band lines with sparse and dense regions."""
    
    center_point = center_point.upper()
    if center_point not in CENTERS:
        raise ValueError(f"Unknown center point: {center_point}. Choose from G, K, or M.")
    
    cx, cy, cz = CENTERS[center_point]
    
    # Parse ranges
    sparse_x_min, sparse_x_max = map(float, sparse_x_range.split(","))
    cone_x_min, cone_x_max = map(float, cone_x_range.split(","))
    
    # Both the lines and the points along them include the center point
    sparse_x_positions, cone_x_positions = line_positions(
        center_point, sparse_x_range, sparse_density, cone_x_range, cone_density)
    y_start, y_end, points_per_line, note = fit_line_to_center(center_point, y_range, points_per_line)
    
    # Combine all positions
    all_x_positions = np.concatenate([sparse_x_positions, cone_x_positions])
    
    # Remove duplicates and sort
    unique_x_positions = remove_duplicate_lines(all_x_positions)
    
    # Generate output band lines
    lines = []
    center_line_idx = None
    
    for i, x in enumerate(unique_x_positions):
        # Start and end points of the line
        start_point = f"{x:16.12f} {y_start:16.12f} {cz:16.12f}"
        end_point = f"{x:16.12f} {y_end:16.12f} {cz:16.12f}"
        
        # Generate labels
        label_start = f"{center_point}{i+1}"
        label_end = f"A{i+1}"
        
        # Special label for the line through the center
        if abs(x - cx) < 1e-6:
            label_start = f"{center_point}*"
            label_end = "A*"
            center_line_idx = i
        
        # Format the output band line
        line = f"output band {start_point} {end_point} {points_per_line:4d} {label_start} {label_end}"
        lines.append(line)
    
    # Write to file
    with open(output_file, 'w') as f:
        f.write(f"# FHI-aims band structure lines around {center_point} point\n")
        f.write(f"# Sparse grid: {sparse_density} lines from x={sparse_x_min} to x={sparse_x_max}\n")
        f.write(f"# Dense grid: {cone_density} lines from x={cone_x_min} to x={cone_x_max}\n")
        f.write(f"# Total unique lines: {len(unique_x_positions)}\n")
        if center_line_idx is not None:
            f.write(f"# Center line at index {center_line_idx+1} (marked with *)\n")
        f.write(f"# Each line goes from y={y_start} to y={y_end} with {points_per_line} points\n")
        if note:
            f.write(f"# {note}\n")
        if center_point == "K":
            f.write("# K = (1/3, 1/3) requires 120 degrees between the lattice vectors a1 and a2\n")
        f.write("\n")
        
        for line in lines:
            f.write(line + "\n")
    
    return lines, unique_x_positions

def visualize_lines(center_point, sparse_x_range, sparse_density, 
                   cone_x_range, cone_density, y_range):
    """Visualize the generated k-path lines with sparse and dense regions."""
    try:
        import matplotlib.pyplot as plt
        
        center_point = center_point.upper()
        cx, cy = CENTERS[center_point][:2]
        
        # Parse ranges
        sparse_x_min, sparse_x_max = map(float, sparse_x_range.split(","))
        cone_x_min, cone_x_max = map(float, cone_x_range.split(","))
        y_start, y_end = map(float, y_range.split(","))
        
        sparse_x, cone_x = line_positions(center_point, sparse_x_range, sparse_density,
                                          cone_x_range, cone_density)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot sparse lines
        for x in sparse_x:
            ax.plot([x, x], [y_start, y_end], 'b-', alpha=0.3, linewidth=1, label='Sparse' if x == sparse_x[0] else '')
        
        # Plot dense lines
        for x in cone_x:
            ax.plot([x, x], [y_start, y_end], 'r-', alpha=0.6, linewidth=1.5, label='Dense' if x == cone_x[0] else '')
        
        # Highlight the center point
        ax.plot(cx, cy, 'k*', markersize=20, label=f'{center_point} point')
        ax.axvline(cx, color='k', linestyle='--', alpha=0.5, linewidth=0.8)
        
        # Add shaded regions
        ax.axvspan(cone_x_min, cone_x_max, alpha=0.1, color='red', label='Dense region')
        ax.axvspan(sparse_x_min, sparse_x_max, alpha=0.05, color='blue', label='Sparse region')
        
        # Add labels
        ax.set_xlabel('$k_x$')
        ax.set_ylabel('$k_y$')
        ax.set_title(f'Band Structure Lines around {center_point} point')
        ax.grid(True, alpha=0.3)
        
        # Custom legend to avoid duplicates
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='best')
        
        plt.tight_layout()
        plt.show()
        
    except ImportError:
        print("Matplotlib not available for visualization")

def launch_gui():
    """Launch the GUI for FHI-aims band structure lines generation."""
    root = tk.Tk()
    root.title("FHI-aims Band Structure Lines Generator (Two-tier)")
    root.geometry("500x450")

    labels = [
        "Center point (G, K, or M):",
        "Sparse X range (min,max):",
        "Sparse density (number of lines):",
        "Cone X range (min,max):",
        "Cone density (number of lines):",
        "Y range for all lines (start,end):",
        "Points per line:",
    ]
    entries = []

    for i, label in enumerate(labels):
        tk.Label(root, text=label).grid(row=i, column=0, sticky="e", padx=5, pady=5)
        e = tk.Entry(root, width=25)
        e.grid(row=i, column=1, padx=5, pady=5)
        entries.append(e)

    # Set default values
    entries[0].insert(0, "G")  # Center point
    entries[1].insert(0, "-0.2,0.2")  # Sparse X range
    entries[2].insert(0, "10")  # Sparse density
    entries[3].insert(0, "-0.05,0.05")  # Cone X range
    entries[4].insert(0, "10")  # Cone density
    entries[5].insert(0, "0.0,0.5")  # Y range
    entries[6].insert(0, "41")  # Points per line

    # Add example text
    example_text = """Example for Gamma point:
    Sparse grid: 10 lines from -0.2 to 0.2
    Dense grid: 10 lines from -0.05 to 0.05 (includes Γ)
    
Example for K point:
    Sparse grid: 10 lines from 0.133 to 0.533 (K_x ± 0.2)
    Dense grid: 10 lines from 0.283 to 0.383 (K_x ± 0.05, includes K)"""
    
    tk.Label(root, text=example_text, font=("Arial", 9), fg="gray", justify="left").grid(
        row=len(labels), column=0, columnspan=2, padx=5, pady=10)

    def submit():
        try:
            center_point = entries[0].get().strip()
            sparse_x_range = entries[1].get().strip()
            sparse_density = int(entries[2].get().strip())
            cone_x_range = entries[3].get().strip()
            cone_density = int(entries[4].get().strip())
            y_range = entries[5].get().strip()
            points_per_line = int(entries[6].get().strip())

            # Validate inputs
            if not all([center_point, sparse_x_range, cone_x_range, y_range]):
                raise ValueError("Please fill in all fields")

            output_file = filedialog.asksaveasfilename(
                defaultextension=".txt", 
                filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
                initialfile=f"band_lines_{center_point.lower()}_twotier.txt"
            )
            if not output_file:
                return

            lines, x_positions = generate_band_lines(
                center_point, sparse_x_range, sparse_density,
                cone_x_range, cone_density, y_range, 
                points_per_line, output_file
            )
            
            # Show statistics
            stats = f"Generated band structure lines:\n"
            stats += f"- Sparse grid: {sparse_density} lines requested\n"
            stats += f"- Dense grid: {cone_density} lines requested\n"
            stats += f"- Total unique lines: {len(lines)}\n"
            stats += f"- Duplicates removed: {sparse_density + cone_density - len(lines)}\n"
            note = fit_line_to_center(center_point.upper(), y_range, points_per_line)[3]
            if note:
                stats += f"\n{note}\n"
            if center_point.upper() == "K":
                stats += "\nK = (1/3, 1/3) requires 120 degrees between a1 and a2.\n"
            stats += f"\nSaved to: {output_file}"
            
            messagebox.showinfo("Success", stats)
            
            # Optional visualization
            try:
                visualize_lines(center_point, sparse_x_range, sparse_density,
                              cone_x_range, cone_density, y_range)
            except:
                pass
                
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred:\n{str(e)}")

    def show_help():
        help_text = """This tool generates two-tier band structure lines for FHI-aims:

1. SPARSE GRID: Background coverage over a wider range
   - Does NOT need to include the center point
   
2. DENSE GRID: Detailed coverage around the Dirac cone
   - ALWAYS includes the exact center point
   - The points along the lines are adjusted to include it too
   
The tool automatically:
- Removes duplicate lines
- Sorts lines by x-coordinate
- Marks the center line with * in labels

Output format:
output band start_kx start_ky start_kz end_kx end_ky end_kz n_points label_start label_end"""
        
        messagebox.showinfo("Help", help_text)

    # Buttons
    button_frame = tk.Frame(root)
    button_frame.grid(row=len(labels)+1, column=0, columnspan=2, pady=10)
    
    tk.Button(button_frame, text="Generate Lines", command=submit, 
              bg="lightblue", width=15).pack(side="left", padx=5)
    tk.Button(button_frame, text="Help", command=show_help, 
              width=10).pack(side="left", padx=5)

    root.mainloop()

if __name__ == "__main__":
    launch_gui()