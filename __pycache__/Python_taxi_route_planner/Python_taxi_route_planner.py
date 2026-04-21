"""
turku_taxi_gui_auto.py

Standalone GUI for visualizing Dijkstra and A* route planning on a small Turku-inspired graph.
Enhancement: when you press Run the GUI will automatically and smoothly step through the algorithm.
Edge weights are used as the timing for transitions (interpreted as seconds, scaled by speed_scale).

Run:
    python turku_taxi_gui_auto.py
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import heapq
import math
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

# -------------------------
# Graph definition & coords
# -------------------------
coords = {
    "Harbor":        (1.0, 2.5),
    "Castle":        (2.0, 1.5),

    "PortArthur":    (3.5, 3.5),
    "Kakola":        (3.5, 1.5),

    "TrainStation":  (5.0, 5.0),
    "Market":    (5.0, 2.5),

    "University":    (7.0, 4.5),
    "Kupittaa":      (7.0, 3.0),

      
}



# weights interpreted as seconds for animation timing (you can treat them as minutes if you prefer;
# the GUI uses a speed_scale to speed up the animation)
graph = {
    "Harbor": [
        ("Castle", 1),
        ("PortArthur", 5),
        
    ],

    "Castle": [
        ("Kakola", 6)
    ],

    "PortArthur": [
        ("Harbor", 5),
        ("Kakola", 4),
        ("TrainStation", 5),
        ("Market", 6)
    ],

    "Kakola": [
        ("Castle", 6),
        ("PortArthur", 4),
        ("Market", 3)
    ],

    "TrainStation": [
        ("University", 6), 
        ("Market", 5),
        ("PortArthur", 5),
        
    ],

    "Market": [
        ("PortArthur", 6),
        ("Kakola", 3),
        ("University", 4),
        ("Kupittaa", 5)
    ],

    "University": [
        ("Market", 4),
        ("Kupittaa", 3)
    ],

    "Kupittaa": [
        ("Market", 5),
        ("University", 3)
    ]
}


# -------------------------
# Utilities
# -------------------------
def euclidean(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])

def frontier_snapshot(pq):
    items = [(prio, node, g) for prio, cnt, node, g in pq]
    items.sort(key=lambda x: x[0])
    return items

def edge_weight(u, v):
    for nb, w in graph.get(u, []):
        if nb == v:
            return w
    return None

# -------------------------
# Dijkstra with logs
# -------------------------
def dijkstra_with_logs(graph, start, goal):
    counter = 0
    frontier = [(0.0, counter, start, 0.0)]
    heapq.heapify(frontier)
    came_from = {start: None}
    g_cost = {n: float('inf') for n in graph}
    g_cost[start] = 0.0
    visited = set()
    logs = []
    expansions = 0

    while frontier:
        prio, _, current, _ = heapq.heappop(frontier)
        if current in visited:
            continue
        visited.add(current)
        expansions += 1

        snapshot = {
            "expanded": current,
            "priority": prio,
            "g_cost": dict(sorted(g_cost.items())),
            "frontier": frontier_snapshot(frontier),
            "updates": []
        }

        if current == goal:
            # attach final path
            path = []
            cur = goal
            while cur is not None:
                path.append(cur)
                cur = came_from[cur]
            path.reverse()
            snapshot['path'] = path
            logs.append(snapshot)
            break

        for neighbor, w in graph[current]:
            new_g = g_cost[current] + w
            if new_g < g_cost[neighbor]:
                old = g_cost[neighbor]
                g_cost[neighbor] = new_g
                came_from[neighbor] = current
                counter += 1
                heapq.heappush(frontier, (new_g, counter, neighbor, new_g))
                # include the edge weight so the GUI can use it as timing
                snapshot["updates"].append((neighbor, old, new_g, w))
        logs.append(snapshot)

    final_path = logs[-1].get('path', []) if logs else []
    total_cost = g_cost.get(goal, float('inf'))
    return {"path": final_path, "cost": total_cost, "logs": logs, "expansions": expansions}

# -------------------------
# A* with logs
# -------------------------
def astar_with_logs(graph, coords, start, goal):
    counter = 0
    h0 = euclidean(coords[start], coords[goal])
    frontier = [(h0, counter, start, 0.0)]
    heapq.heapify(frontier)
    came_from = {start: None}
    g_cost = {n: float('inf') for n in graph}
    g_cost[start] = 0.0
    visited = set()
    logs = []
    expansions = 0

    while frontier:
        f, _, current, _ = heapq.heappop(frontier)
        if current in visited:
            continue
        visited.add(current)
        expansions += 1

        snapshot = {
            "expanded": current,
            "priority_f": f,
            "g_cost": dict(sorted(g_cost.items())),
            "frontier": frontier_snapshot(frontier),
            "updates": []
        }

        if current == goal:
            path = []
            cur = goal
            while cur is not None:
                path.append(cur)
                cur = came_from[cur]
            path.reverse()
            snapshot['path'] = path
            logs.append(snapshot)
            break

        for neighbor, w in graph[current]:
            tentative_g = g_cost[current] + w
            if tentative_g < g_cost[neighbor]:
                old = g_cost[neighbor]
                g_cost[neighbor] = tentative_g
                came_from[neighbor] = current
                counter += 1
                h = euclidean(coords[neighbor], coords[goal])
                f_new = tentative_g + h
                heapq.heappush(frontier, (f_new, counter, neighbor, tentative_g))
                snapshot["updates"].append((neighbor, old, tentative_g, w, round(h,2), round(f_new,2)))
        logs.append(snapshot)

    final_path = logs[-1].get('path', []) if logs else []
    total_cost = g_cost.get(goal, float('inf'))
    return {"path": final_path, "cost": total_cost, "logs": logs, "expansions": expansions}

# -------------------------
# Plot helpers
# -------------------------
FIGSIZE = (7, 5)

def plot_graph_base(ax, coords, graph, title="Turku-inspired graph"):
    ax.clear()
    for u, nbrs in graph.items():
        x1, y1 = coords[u]
        for v, w in nbrs:
            x2, y2 = coords[v]
            ax.plot([x1, x2], [y1, y2], color='lightgray', linewidth=1, zorder=1)
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mx, my, str(w), color='dimgray', fontsize=8, zorder=2)
    for n, (x, y) in coords.items():
        ax.scatter(x, y, s=120, color='skyblue', edgecolor='k', zorder=3)
        ax.text(x + 0.12, y + 0.12, n, fontsize=9, zorder=4)
    ax.set_title(title)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')

def plot_step(ax, logs, step_index, start, goal):
    plot_graph_base(ax, coords, graph, title=f"Step {step_index+1} / {len(logs)}")
    s = logs[step_index]
    expanded = s['expanded']
    ex_x, ex_y = coords[expanded]
    ax.scatter(ex_x, ex_y, s=220, color='orange', edgecolor='k', zorder=6)
    ax.text(ex_x + 0.12, ex_y + 0.12, f"{expanded} (expanded)", fontsize=9, zorder=7)

    # frontier nodes
    for prio, node, g in s['frontier']:
        x, y = coords[node]
        ax.scatter(x, y, s=120, color='yellow', edgecolor='k', zorder=5)
        ax.text(x + 0.12, y - 0.12, f"{node}\nprio={prio:.2f}\ng={g:.1f}", fontsize=8, zorder=7)

    # if final path present in snapshot, draw it
    if 'path' in s and s['path']:
        path = s['path']
        for a, b in zip(path[:-1], path[1:]):
            x1, y1 = coords[a]
            x2, y2 = coords[b]
            ax.plot([x1, x2], [y1, y2], color='red', linewidth=3, zorder=8)
        for n in path:
            x, y = coords[n]
            ax.scatter(x, y, s=160, color='lightgreen', edgecolor='k', zorder=9)

    # mark start and goal
    sx, sy = coords[start]
    gx, gy = coords[goal]
    ax.scatter(sx, sy, s=180, color='blue', edgecolor='k', zorder=10)
    ax.text(sx + 0.12, sy - 0.12, "Start", color='white', fontsize=9, zorder=11, bbox=dict(facecolor='blue', alpha=0.6, pad=1))
    ax.scatter(gx, gy, s=180, color='purple', edgecolor='k', zorder=10)
    ax.text(gx + 0.12, gy - 0.12, "Goal", color='white', fontsize=9, zorder=11, bbox=dict(facecolor='purple', alpha=0.6, pad=1))

# -------------------------
# Tkinter GUI with automatic playback
# -------------------------
class RoutePlannerGUI:
    def __init__(self, master):
        self.master = master
        master.title("Turku Taxi Route Planner - Auto Visualizer")

        # Top controls
        control_frame = ttk.Frame(master)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=6, pady=6)

        ttk.Label(control_frame, text="Start:").grid(row=0, column=0, sticky=tk.W, padx=2)
        self.start_var = tk.StringVar(value="Harbor")
        self.start_cb = ttk.Combobox(control_frame, textvariable=self.start_var, values=sorted(coords.keys()), state="readonly", width=14)
        self.start_cb.grid(row=0, column=1, padx=2)

        ttk.Label(control_frame, text="Goal:").grid(row=0, column=2, sticky=tk.W, padx=2)
        self.goal_var = tk.StringVar(value="University")
        self.goal_cb = ttk.Combobox(control_frame, textvariable=self.goal_var, values=sorted(coords.keys()), state="readonly", width=14)
        self.goal_cb.grid(row=0, column=3, padx=2)

        ttk.Label(control_frame, text="Algorithm:").grid(row=0, column=4, sticky=tk.W, padx=2)
        self.algo_var = tk.StringVar(value="A*")
        self.algo_cb = ttk.Combobox(control_frame, textvariable=self.algo_var, values=["Dijkstra", "A*"], state="readonly", width=10)
        self.algo_cb.grid(row=0, column=5, padx=2)

        self.run_btn = ttk.Button(control_frame, text="Run (Auto)", command=self.run_search)
        self.run_btn.grid(row=0, column=6, padx=6)

        # Speed control (scale factor applied to edge weights to make animation faster/slower)
        ttk.Label(control_frame, text="Speed scale:").grid(row=0, column=7, sticky=tk.W, padx=2)
        self.speed_var = tk.DoubleVar(value=0.6)  # 1.0 = real seconds, <1 faster
        self.speed_scale = ttk.Scale(control_frame, from_=0.1, to=2.0, orient=tk.HORIZONTAL, variable=self.speed_var)
        self.speed_scale.grid(row=0, column=8, padx=2)

        # Middle: matplotlib canvas
        fig, self.ax = plt.subplots(figsize=FIGSIZE)
        plot_graph_base(self.ax, coords, graph, title="Turku-inspired graph")
        self.canvas = FigureCanvasTkAgg(fig, master)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)

        # Bottom controls: navigation and log
        bottom_frame = ttk.Frame(master)
        bottom_frame.pack(side=tk.TOP, fill=tk.X, padx=6, pady=6)

        self.prev_btn = ttk.Button(bottom_frame, text="Prev", command=self.prev_step)
        self.prev_btn.grid(row=0, column=0, padx=2)
        self.step_var = tk.IntVar(value=0)
        self.step_label = ttk.Label(bottom_frame, text="Step: 0 / 0")
        self.step_label.grid(row=0, column=1, padx=6)
        self.next_btn = ttk.Button(bottom_frame, text="Next", command=self.next_step)
        self.next_btn.grid(row=0, column=2, padx=2)

        # Slider
        self.slider = ttk.Scale(bottom_frame, from_=0, to=0, orient=tk.HORIZONTAL, command=self.on_slider)
        self.slider.grid(row=0, column=3, sticky="we", padx=6)
        bottom_frame.columnconfigure(3, weight=1)

        # Log area
        self.log = scrolledtext.ScrolledText(master, height=10, wrap=tk.WORD)
        self.log.pack(side=tk.TOP, fill=tk.BOTH, expand=False, padx=6, pady=6)

        # Internal state
        self.current_logs = []
        self.current_path = []
        self.current_cost = None
        self.current_expansions = 0
        self.current_step = 0
        self.playing = False
        self.after_id = None

    def run_search(self):
        start = self.start_var.get()
        goal = self.goal_var.get()
        algo = self.algo_var.get()
        if start == goal:
            messagebox.showinfo("Invalid selection", "Start and goal must be different.")
            return
        self.log.delete(1.0, tk.END)
        self.log.insert(tk.END, f"Running {algo} from {start} to {goal}...\n")
        self.master.update_idletasks()

        if algo == "Dijkstra":
            res = dijkstra_with_logs(graph, start, goal)
        else:
            res = astar_with_logs(graph, coords, start, goal)

        self.current_logs = res['logs']
        self.current_path = res['path']
        self.current_cost = res['cost']
        self.current_expansions = res['expansions']
        self.current_step = 0

        nsteps = len(self.current_logs)
        self.slider.configure(to=max(0, nsteps-1))
        self.slider.set(0)
        self.update_step_label()
        self.log.insert(tk.END, f"Done. Path: {self.current_path}  Cost: {self.current_cost}  Expansions: {self.current_expansions}\n")
        # start automatic playback
        self.playing = True
        self.auto_play_step(0)

    def auto_play_step(self, idx):
        """Automatically step through logs. For each snapshot we wait a delay derived from the largest
        edge weight among updates in that snapshot (or a small default). When the final path is reached,
        animate the vehicle along the path using edge weights as segment durations."""
        if not self.playing or not self.current_logs:
            return
        idx = max(0, min(idx, len(self.current_logs)-1))
        self.current_step = idx
        self.show_step(idx)

        # If this snapshot contains the final path, animate the vehicle along the path
        s = self.current_logs[idx]
        if 'path' in s and s['path']:
            # animate vehicle along final path segments
            path = s['path']
            # schedule segment-by-segment animation
            self.animate_along_path(path, 0)
            return

        # compute delay: use max edge weight among updates in this snapshot (fallback 0.6s)
        max_w = 0.0
        for upd in s.get('updates', []):
            # updates for Dijkstra: (neighbor, old, newg, w)
            # updates for A*: (neighbor, old, tentative_g, w, h, fnew)
            if len(upd) >= 4:
                w = upd[3]
                if isinstance(w, (int, float)):
                    max_w = max(max_w, w)
        if max_w <= 0:
            delay_s = 0.6  # default short pause
        else:
            # apply speed scale (smaller -> faster)
            delay_s = max_w * float(self.speed_var.get())
        # convert to milliseconds for after()
        delay_ms = int(delay_s * 1000)
        # schedule next snapshot
        next_idx = idx + 1
        if next_idx < len(self.current_logs):
            # cancel previous if any
            if self.after_id:
                self.master.after_cancel(self.after_id)
            self.after_id = self.master.after(delay_ms, lambda: self.auto_play_step(next_idx))
        else:
            # finished snapshots; stop playing
            self.playing = False

    def animate_along_path(self, path, seg_idx):
        """Animate a moving marker along the final path. Each segment uses the edge weight as duration."""
        if seg_idx >= len(path) - 1:
            # finished animation
            self.playing = False
            return
        a = path[seg_idx]
        b = path[seg_idx + 1]
        w = edge_weight(a, b)
        if w is None:
            w = 0.6
        duration_s = w * float(self.speed_var.get())
        # draw base and path with a moving marker at start of segment
        # We'll perform a simple linear interpolation with a few frames
        frames = max(4, int(duration_s * 10))  # ~10 frames per second
        x1, y1 = coords[a]
        x2, y2 = coords[b]

        def draw_frame(frame):
            t = frame / frames
            xm = x1 + (x2 - x1) * t
            ym = y1 + (y2 - y1) * t
            plot_graph_base(self.ax, coords, graph, title=f"Animating path segment {seg_idx+1}/{len(path)-1}")
            # draw full path in red
            for aa, bb in zip(path[:-1], path[1:]):
                xa, ya = coords[aa]
                xb, yb = coords[bb]
                self.ax.plot([xa, xb], [ya, yb], color='red', linewidth=3, zorder=8)
            # draw moving vehicle
            self.ax.scatter(xm, ym, s=200, color='black', zorder=12)
            self.ax.text(xm + 0.08, ym + 0.08, "Taxi", color='white', fontsize=8, zorder=13, bbox=dict(facecolor='black', alpha=0.7, pad=1))
            # mark start and goal
            sx, sy = coords[self.start_var.get()]
            gx, gy = coords[self.goal_var.get()]
            self.ax.scatter(sx, sy, s=160, color='blue', edgecolor='k', zorder=10)
            self.ax.scatter(gx, gy, s=160, color='purple', edgecolor='k', zorder=10)
            self.canvas.draw_idle()

        # schedule frames
        interval_ms = max(20, int(duration_s * 1000 / frames))
        for f in range(frames):
            self.master.after(f * interval_ms, lambda fr=f: draw_frame(fr))
        # schedule next segment after full duration
        self.master.after(int(duration_s * 1000) + 50, lambda: self.animate_along_path(path, seg_idx + 1))

    def show_step(self, idx):
        if not self.current_logs:
            return
        idx = max(0, min(idx, len(self.current_logs)-1))
        self.current_step = idx
        s = self.current_logs[idx]
        # update plot
        plot_step(self.ax, self.current_logs, idx, self.start_var.get(), self.goal_var.get())
        self.canvas.draw_idle()
        # update textual log for this step
        self.log.insert(tk.END, f"\n--- Step {idx+1} ---\n")
        self.log.insert(tk.END, f"Expanded: {s['expanded']}\n")
        if 'priority_f' in s:
            self.log.insert(tk.END, f"Priority f: {s['priority_f']:.2f}\n")
        else:
            self.log.insert(tk.END, f"Priority g: {s['priority']:.2f}\n")
        frontier_str = ", ".join([f"{node}(prio={prio:.2f}, g={g:.1f})" for prio, node, g in s['frontier']]) or "(empty)"
        self.log.insert(tk.END, f"Frontier: {frontier_str}\n")
        if s['updates']:
            for u in s['updates']:
                # Dijkstra update: (neighbor, old, newg, w)
                # A* update: (neighbor, old, tentative_g, w, h, fnew)
                if len(u) >= 4:
                    neighbor = u[0]
                    old = u[1]
                    newg = u[2]
                    w = u[3]
                    self.log.insert(tk.END, f"Update: {neighbor} g: {old} -> {newg}  edge_time={w}s\n")
                else:
                    self.log.insert(tk.END, f"Update: {u}\n")
        else:
            self.log.insert(tk.END, "Updates: (none)\n")
        self.update_step_label()

    def prev_step(self):
        # stop auto-play if user navigates manually
        self.playing = False
        if self.after_id:
            try:
                self.master.after_cancel(self.after_id)
            except Exception:
                pass
        if self.current_step > 0:
            self.current_step -= 1
            self.slider.set(self.current_step)
            self.show_step(self.current_step)

    def next_step(self):
        # stop auto-play if user navigates manually
        self.playing = False
        if self.after_id:
            try:
                self.master.after_cancel(self.after_id)
            except Exception:
                pass
        if self.current_logs and self.current_step < len(self.current_logs)-1:
            self.current_step += 1
            self.slider.set(self.current_step)
            self.show_step(self.current_step)

    def on_slider(self, val):
        # stop auto-play if user moves slider
        self.playing = False
        if self.after_id:
            try:
                self.master.after_cancel(self.after_id)
            except Exception:
                pass
        try:
            idx = int(float(val))
        except Exception:
            idx = 0
        if self.current_logs:
            self.show_step(idx)

    def update_step_label(self):
        total = len(self.current_logs)
        self.step_label.config(text=f"Step: {self.current_step+1} / {total if total>0 else 0}")

# -------------------------
# Run the GUI
# -------------------------
def main():
    root = tk.Tk()
    app = RoutePlannerGUI(root)
    root.geometry("1100x820")
    root.mainloop()

if __name__ == "__main__":
    main()