import numpy as np
import matplotlib.pyplot as plt
import heapq
import os
from collections import defaultdict

# Create output folder
output_dir = "practical_8_outputs"
os.makedirs(output_dir, exist_ok=True)

def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def get_neighbors(pos, grid):
    r, c = pos
    directions = [(-1,0),(1,0),(0,-1),(0,1)]
    neighbors = []
    for dr, dc in directions:
        nr, nc = r + dr, c + dc
        if 0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1] and grid[nr, nc] == 0:
            neighbors.append((nr, nc))
    return neighbors

def reconstruct_path(came_from, current):
    path = []
    while current is not None:
        path.append(current)
        current = came_from.get(current)
    return path[::-1]

def dijkstra(grid, start, goal):
    frontier = []
    heapq.heappush(frontier, (0, start))
    came_from = {}
    cost_so_far = {start: 0}
    came_from[start] = None

    while frontier:
        _, current = heapq.heappop(frontier)
        if current == goal:
            break
        for next_pos in get_neighbors(current, grid):
            new_cost = cost_so_far[current] + 1
            if next_pos not in cost_so_far or new_cost < cost_so_far[next_pos]:
                cost_so_far[next_pos] = new_cost
                heapq.heappush(frontier, (new_cost, next_pos))
                came_from[next_pos] = current
    return reconstruct_path(came_from, goal)

def a_star(grid, start, goal):
    frontier = []
    heapq.heappush(frontier, (0, start))
    came_from = {}
    g_score = defaultdict(lambda: float('inf'))
    g_score[start] = 0
    f_score = defaultdict(lambda: float('inf'))
    f_score[start] = heuristic(start, goal)
    came_from[start] = None

    while frontier:
        _, current = heapq.heappop(frontier)
        if current == goal:
            break
        for next_pos in get_neighbors(current, grid):
            tentative_g = g_score[current] + 1
            if tentative_g < g_score[next_pos]:
                came_from[next_pos] = current
                g_score[next_pos] = tentative_g
                f_score[next_pos] = tentative_g + heuristic(next_pos, goal)
                heapq.heappush(frontier, (f_score[next_pos], next_pos))
    return reconstruct_path(came_from, goal)

# ====================== COLORED BOX PLOT FUNCTION ======================
def plot_colored_path(grid, path, start, goal, title, color, filename):
    fig, ax = plt.subplots(figsize=(9, 9))
    
    # Background grid (white = free, black = obstacle)
    display_grid = grid.copy()
    ax.imshow(display_grid, cmap='binary', origin='upper')
    
    # Color the path cells
    if path:
        for r, c in path:
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, 
                                     facecolor=color, alpha=0.7, edgecolor='black', linewidth=1.5))
    
    # Start and Goal
    ax.add_patch(plt.Rectangle((start[1]-0.5, start[0]-0.5), 1, 1, 
                              facecolor='lime', alpha=0.9, edgecolor='black', linewidth=2))
    ax.add_patch(plt.Rectangle((goal[1]-0.5, goal[0]-0.5), 1, 1, 
                              facecolor='red', alpha=0.9, edgecolor='black', linewidth=2))
    
    # Grid lines (snake game style)
    for i in range(grid.shape[0] + 1):
        ax.axhline(i - 0.5, color='gray', linewidth=1)
    for j in range(grid.shape[1] + 1):
        ax.axvline(j - 0.5, color='gray', linewidth=1)
    
    ax.set_title(title, fontsize=14, pad=15)
    ax.set_xlabel('Column')
    ax.set_ylabel('Row')
    ax.set_xticks(range(grid.shape[1]))
    ax.set_yticks(range(grid.shape[0]))
    
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=350, bbox_inches='tight')
    print(f"Plot saved: {save_path}")
    plt.show()

# ====================== DEFAULT GRID ======================
grid = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 1, 1, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 1, 0],
    [0, 1, 1, 0, 0, 0, 1, 1, 0],
    [0, 0, 0, 0, 1, 1, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 1, 1, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0]
])

start = (0, 0)
goal  = (7, 8)

# ====================== MAIN MENU ======================
print("="*85)
print("          PRACTICAL 8: A* AND DIJKSTRA SEARCH ALGORITHM")
print("="*85)

while True:
    print("\n" + "="*70)
    print("                        MENU")
    print("="*70)
    print("1. Run Dijkstra and A* (Separate Colored Plots)")
    print("2. Change Start and Goal Position")
    print("3. View Saved Plots Folder")
    print("4. Exit")
    print("="*70)

    choice = input("\nEnter your choice (1-4): ").strip()

    if choice == '4':
        print("\nExiting Practical 8. Best of luck!")
        break

    elif choice == '2':
        print("\nEnter new Start (row col):")
        sr = int(input("Start Row: "))
        sc = int(input("Start Col: "))
        print("Enter new Goal (row col):")
        gr = int(input("Goal Row: "))
        gc = int(input("Goal Col: "))
        start = (sr, sc)
        goal = (gr, gc)
        print(f"Positions updated → Start: {start}, Goal: {goal}")

    elif choice == '1':
        print("\nComputing paths... Please wait.")
        
        path_dijkstra = dijkstra(grid, start, goal)
        path_astar = a_star(grid, start, goal)

        print(f"Dijkstra Path Length : {len(path_dijkstra)-1 if path_dijkstra else 'No Path Found'}")
        print(f"A* Path Length       : {len(path_astar)-1 if path_astar else 'No Path Found'}")

        # Plot Dijkstra separately (Orange-Red boxes)
        plot_colored_path(grid, path_dijkstra, start, goal, 
                         f"Dijkstra Algorithm Path\nStart: {start} | Goal: {goal}", 
                         'orange', 
                         f"dijkstra_start{start}_goal{goal}.png")

        # Plot A* separately (Cyan-Blue boxes)
        plot_colored_path(grid, path_astar, start, goal, 
                         f"A* Algorithm Path\nStart: {start} | Goal: {goal}", 
                         'cyan', 
                         f"astar_start{start}_goal{goal}.png")

        # Save text summary
        with open(os.path.join(output_dir, "pathfinding_summary.txt"), "a", encoding="utf-8") as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"Start: {start} | Goal: {goal}\n")
            f.write(f"Dijkstra Length: {len(path_dijkstra)-1 if path_dijkstra else 'None'}\n")
            f.write(f"A* Length      : {len(path_astar)-1 if path_astar else 'None'}\n")

    elif choice == '3':
        print(f"\nAll plots are saved in folder: {output_dir}")

    else:
        print("Invalid choice! Please select 1-4.")

    input("\nPress Enter to continue...")