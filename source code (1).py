import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import random
import math

# ------------------------------------------------------------
# Agent class
# ------------------------------------------------------------
class Agent:
    def __init__(self, x, y, state='S'):
        self.x = x
        self.y = y
        self.state = state          # 'S', 'E', 'I', 'R'
        self.exposed_timer = 0      # steps remaining in exposed stage
        self.infected_timer = 0     # steps remaining in infected stage

# ------------------------------------------------------------
# Simulation class
# ------------------------------------------------------------
class SEIRSimulation:
    def __init__(self, root):
        self.root = root
        self.root.title("SEIR Agent-Based Pandemic Simulation")
        self.root.geometry("1400x800")

        # Simulation parameters (defaults)
        self.num_agents = 200
        self.world_width = 500
        self.world_height = 500
        self.infection_radius = 20.0
        self.infection_prob = 0.3
        self.recovery_duration = 180    # frames
        self.incubation_duration = 60   # frames (exposed -> infectious)
        self.move_speed = 2.0
        self.lockdown = False
        self.paused = False
        self.running = True

        # Agent list
        self.agents = []

        # Data for curves
        self.history = {'S': [], 'E': [], 'I': [], 'R': []}
        self.time_step = 0

        # Set up GUI
        self.setup_controls()
        self.setup_plots()

        # Start simulation
        self.reset()
        self.update()

    # --------------------------------------------------------
    # GUI Controls
    # --------------------------------------------------------
    def setup_controls(self):
        control_frame = ttk.LabelFrame(self.root, text="Simulation Controls", padding=10)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)

        # Number of agents
        ttk.Label(control_frame, text="Number of Agents").grid(row=0, column=0, sticky='w')
        self.num_agents_var = tk.IntVar(value=self.num_agents)
        ttk.Scale(control_frame, from_=50, to=500, orient=tk.HORIZONTAL,
                  variable=self.num_agents_var, command=self.on_num_agents_change).grid(row=0, column=1)
        ttk.Label(control_frame, textvariable=self.num_agents_var).grid(row=0, column=2)

        # Infection radius
        ttk.Label(control_frame, text="Infection Radius (px)").grid(row=1, column=0, sticky='w')
        self.radius_var = tk.DoubleVar(value=self.infection_radius)
        ttk.Scale(control_frame, from_=5, to=100, orient=tk.HORIZONTAL,
                  variable=self.radius_var, command=self.on_radius_change).grid(row=1, column=1)
        ttk.Label(control_frame, textvariable=self.radius_var).grid(row=1, column=2)

        # Infection probability
        ttk.Label(control_frame, text="Infection Probability").grid(row=2, column=0, sticky='w')
        self.prob_var = tk.DoubleVar(value=self.infection_prob)
        ttk.Scale(control_frame, from_=0.0, to=1.0, orient=tk.HORIZONTAL,
                  variable=self.prob_var, command=self.on_prob_change).grid(row=2, column=1)
        ttk.Label(control_frame, textvariable=self.prob_var).grid(row=2, column=2)

        # Movement speed
        ttk.Label(control_frame, text="Movement Speed (px/frame)").grid(row=3, column=0, sticky='w')
        self.speed_var = tk.DoubleVar(value=self.move_speed)
        ttk.Scale(control_frame, from_=0.5, to=5.0, orient=tk.HORIZONTAL,
                  variable=self.speed_var, command=self.on_speed_change).grid(row=3, column=1)
        ttk.Label(control_frame, textvariable=self.speed_var).grid(row=3, column=2)

        # Recovery duration (frames)
        ttk.Label(control_frame, text="Recovery Duration (frames)").grid(row=4, column=0, sticky='w')
        self.recovery_var = tk.IntVar(value=self.recovery_duration)
        ttk.Scale(control_frame, from_=30, to=500, orient=tk.HORIZONTAL,
                  variable=self.recovery_var, command=self.on_recovery_change).grid(row=4, column=1)
        ttk.Label(control_frame, textvariable=self.recovery_var).grid(row=4, column=2)

        # Incubation duration (frames)
        ttk.Label(control_frame, text="Incubation Duration (frames)").grid(row=5, column=0, sticky='w')
        self.incubation_var = tk.IntVar(value=self.incubation_duration)
        ttk.Scale(control_frame, from_=10, to=300, orient=tk.HORIZONTAL,
                  variable=self.incubation_var, command=self.on_incubation_change).grid(row=5, column=1)
        ttk.Label(control_frame, textvariable=self.incubation_var).grid(row=5, column=2)

        # Lockdown checkbox
        self.lockdown_var = tk.BooleanVar(value=self.lockdown)
        ttk.Checkbutton(control_frame, text="Lockdown (slower movement, reduced infection)",
                        variable=self.lockdown_var, command=self.on_lockdown_change).grid(row=6, column=0, columnspan=3, sticky='w')

        # Buttons
        btn_frame = ttk.Frame(control_frame)
        btn_frame.grid(row=7, column=0, columnspan=3, pady=10)
        self.pause_btn = ttk.Button(btn_frame, text="Pause", command=self.toggle_pause)
        self.pause_btn.pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Reset", command=self.reset).pack(side=tk.LEFT, padx=5)

        # Status label
        self.status_var = tk.StringVar(value="Running")
        ttk.Label(control_frame, textvariable=self.status_var, font=('Arial', 10, 'bold')).grid(row=8, column=0, columnspan=3, pady=10)

    # --------------------------------------------------------
    # Callbacks for controls
    # --------------------------------------------------------
    def on_num_agents_change(self, val):
        self.num_agents = int(float(val))
        self.reset()

    def on_radius_change(self, val):
        self.infection_radius = float(val)

    def on_prob_change(self, val):
        self.infection_prob = float(val)

    def on_speed_change(self, val):
        self.move_speed = float(val)

    def on_recovery_change(self, val):
        self.recovery_duration = int(float(val))

    def on_incubation_change(self, val):
        self.incubation_duration = int(float(val))

    def on_lockdown_change(self):
        self.lockdown = self.lockdown_var.get()

    def toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.config(text="Resume" if self.paused else "Pause")
        self.status_var.set("Paused" if self.paused else "Running")

    # --------------------------------------------------------
    # Plotting setup
    # --------------------------------------------------------
    def setup_plots(self):
        # Main frame for plots
        plot_frame = ttk.Frame(self.root)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Left: agent scatter plot
        self.fig_agents = Figure(figsize=(5, 5), dpi=100)
        self.ax_agents = self.fig_agents.add_subplot(111)
        self.ax_agents.set_xlim(0, self.world_width)
        self.ax_agents.set_ylim(0, self.world_height)
        self.ax_agents.set_title("Agent Positions")
        self.ax_agents.set_aspect('equal')
        self.canvas_agents = FigureCanvasTkAgg(self.fig_agents, master=plot_frame)
        self.canvas_agents.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Right: S/E/I/R curves
        self.fig_curves = Figure(figsize=(5, 5), dpi=100)
        self.ax_curves = self.fig_curves.add_subplot(111)
        self.ax_curves.set_title("Epidemic Curves")
        self.ax_curves.set_xlabel("Time step")
        self.ax_curves.set_ylabel("Number of agents")
        self.ax_curves.grid(True)
        self.canvas_curves = FigureCanvasTkAgg(self.fig_curves, master=plot_frame)
        self.canvas_curves.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Line objects (will be updated)
        self.line_S, = self.ax_curves.plot([], [], 'b-', label='Susceptible')
        self.line_E, = self.ax_curves.plot([], [], 'orange', label='Exposed')
        self.line_I, = self.ax_curves.plot([], [], 'r-', label='Infected')
        self.line_R, = self.ax_curves.plot([], [], 'g-', label='Recovered')
        self.ax_curves.legend(loc='upper right')

    # --------------------------------------------------------
    # Simulation logic
    # --------------------------------------------------------
    def reset(self):
        """Create agents: all susceptible except one infected at centre."""
        self.agents.clear()
        centre_x = self.world_width / 2
        centre_y = self.world_height / 2
        for i in range(self.num_agents):
            x = random.uniform(50, self.world_width - 50)
            y = random.uniform(50, self.world_height - 50)
            state = 'S'
            # Patient zero at centre
            if i == 0:
                state = 'I'
            agent = Agent(x, y, state)
            if state == 'I':
                agent.infected_timer = self.recovery_duration
            self.agents.append(agent)

        # Reset history
        self.history = {'S': [], 'E': [], 'I': [], 'R': []}
        self.time_step = 0

        # Update plots immediately
        self.update_plots()

    def update_movement(self):
        """Move all agents (speed reduced during lockdown)."""
        speed = self.move_speed
        if self.lockdown:
            speed *= 0.3
        for agent in self.agents:
            agent.x += random.uniform(-speed, speed)
            agent.y += random.uniform(-speed, speed)
            # Keep inside bounds
            agent.x = max(0, min(self.world_width, agent.x))
            agent.y = max(0, min(self.world_height, agent.y))

    def handle_infections(self):
        """Infectious (I) agents try to infect Susceptible neighbours."""
        # For performance, use a grid or simple O(N^2) for moderate N
        for i, agent in enumerate(self.agents):
            if agent.state != 'I':
                continue
            for other in self.agents:
                if other.state != 'S':
                    continue
                dx = agent.x - other.x
                dy = agent.y - other.y
                dist = math.hypot(dx, dy)
                if dist < self.infection_radius:
                    prob = self.infection_prob
                    if self.lockdown:
                        prob *= 0.3
                    if random.random() < prob:
                        other.state = 'E'
                        other.exposed_timer = self.incubation_duration

    def update_state_transitions(self):
        """Handle Exposed -> Infected -> Recovered timers."""
        for agent in self.agents:
            if agent.state == 'E':
                agent.exposed_timer -= 1
                if agent.exposed_timer <= 0:
                    agent.state = 'I'
                    agent.infected_timer = self.recovery_duration
            elif agent.state == 'I':
                agent.infected_timer -= 1
                if agent.infected_timer <= 0:
                    agent.state = 'R'

    def record_history(self):
        """Append current counts to history."""
        s = sum(1 for a in self.agents if a.state == 'S')
        e = sum(1 for a in self.agents if a.state == 'E')
        i = sum(1 for a in self.agents if a.state == 'I')
        r = self.num_agents - s - e - i
        self.history['S'].append(s)
        self.history['E'].append(e)
        self.history['I'].append(i)
        self.history['R'].append(r)

    def update_plots(self):
        """Update the scatter plot and the curves."""
        # Scatter plot: collect coordinates and colors
        xs = [a.x for a in self.agents]
        ys = [a.y for a in self.agents]
        colors = []
        for a in self.agents:
            if a.state == 'S':
                colors.append('blue')
            elif a.state == 'E':
                colors.append('orange')
            elif a.state == 'I':
                colors.append('red')
            else:
                colors.append('green')
        self.ax_agents.clear()
        self.ax_agents.scatter(xs, ys, c=colors, s=10)
        self.ax_agents.set_xlim(0, self.world_width)
        self.ax_agents.set_ylim(0, self.world_height)
        self.ax_agents.set_title(f"Agents (Step {self.time_step})")
        self.canvas_agents.draw()

        # Update curves
        if self.time_step > 0:
            t = list(range(len(self.history['S'])))
            self.line_S.set_data(t, self.history['S'])
            self.line_E.set_data(t, self.history['E'])
            self.line_I.set_data(t, self.history['I'])
            self.line_R.set_data(t, self.history['R'])
            self.ax_curves.relim()
            self.ax_curves.autoscale_view()
            self.canvas_curves.draw()

    # --------------------------------------------------------
    # Main simulation loop
    # --------------------------------------------------------
    def update(self):
        """Called repeatedly by tkinter's after() method."""
        if self.running and not self.paused:
            self.update_movement()
            self.handle_infections()
            self.update_state_transitions()
            self.record_history()
            self.time_step += 1
            self.update_plots()

        # Continue the loop
        self.root.after(30, self.update)   # ~33 FPS

# ------------------------------------------------------------
# Main entry point
# ------------------------------------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = SEIRSimulation(root)
    root.mainloop()