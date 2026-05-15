import numpy as np
import matplotlib.pyplot as plt
import heapq
from collections import defaultdict

# Grid Map (0 = free, 1 = obstacle)
grid = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 1, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 1, 0],
    [0, 1, 1, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 1, 1, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 1, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0]
])

start = (0, 0)      # (row, col)
goal  = (7, 7)

# Helper Functions
def is_valid(pos, grid):
    r, c = pos
    return 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1] and grid[r, c] == 0

def get_neighbors(pos):
    r, c = pos
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 4-way
    # Add diagonals if you want 8-way: + [(-1,-1),(-1,1),(1,-1),(1,1)]
    return [(r+dr, c+dc) for dr, dc in directions if is_valid((r+dr, c+dc), grid)]

def manhattan(a, b):
    """Heuristic for A* (admissible)"""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def reconstruct_path(came_from, current):
    path = []
    while current is not None:
        path.append(current)
        current = came_from.get(current)
    return path[::-1]  # reverse to get start → goal

# Dijkstra Algorithm
def dijkstra(grid, start, goal):
    frontier = []                           # priority queue
    heapq.heappush(frontier, (0, start))    # (cost, position)
    
    came_from = {}
    cost_so_far = {}
    came_from[start] = None
    cost_so_far[start] = 0
    
    while frontier:
        current_cost, current = heapq.heappop(frontier)
        
        if current == goal:
            break
        
        for next_pos in get_neighbors(current):
            new_cost = cost_so_far[current] + 1  # uniform cost = 1 per step
            if next_pos not in cost_so_far or new_cost < cost_so_far[next_pos]:
                cost_so_far[next_pos] = new_cost
                heapq.heappush(frontier, (new_cost, next_pos))
                came_from[next_pos] = current
    
    return reconstruct_path(came_from, goal)

# A* Algorithm
def a_star(grid, start, goal, heuristic=manhattan):
    frontier = []
    heapq.heappush(frontier, (0, start))  # (priority f, position)
    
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
        
        for next_pos in get_neighbors(current):
            tentative_g = g_score[current] + 1
            
            if tentative_g < g_score[next_pos]:
                came_from[next_pos] = current
                g_score[next_pos] = tentative_g
                f_score[next_pos] = tentative_g + heuristic(next_pos, goal)
                heapq.heappush(frontier, (f_score[next_pos], next_pos))
    
    return reconstruct_path(came_from, goal)

# Run Both Algorithms
print("=== Dijkstra ===")
path_dijkstra = dijkstra(grid, start, goal)
print("Path:", path_dijkstra)
print("Length:", len(path_dijkstra)-1 if path_dijkstra else "No path")

print("\n=== A* (Manhattan heuristic) ===")
path_astar = a_star(grid, start, goal)
print("Path:", path_astar)
print("Length:", len(path_astar)-1 if path_astar else "No path")

# Visualization
def plot_path(grid, path, title, color='r'):
    plt.imshow(grid, cmap='binary', origin='upper')
    if path:
        rows, cols = zip(*path)
        plt.plot(cols, rows, color+'-', linewidth=2, label='Path')
    plt.plot(start[1], start[0], 'go', markersize=10, label='Start')
    plt.plot(goal[1],  goal[0],  'ro', markersize=10, label='Goal')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.axis('equal')

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plot_path(grid, path_dijkstra, "Dijkstra Path", 'r')

plt.subplot(1, 2, 2)
plot_path(grid, path_astar, "A* Path (Manhattan)", 'b')

plt.tight_layout()
plt.savefig('pathfinding_comparison.png')
plt.show()

print("\nPlot saved: pathfinding_comparison.png")