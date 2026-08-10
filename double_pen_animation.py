from manim import *
import numpy as np
import sympy as sm
from scipy.integrate import odeint

m1_val = 1.0          # масса 1 груза
m2_val = 15.0          # масса 2 груза

L1_val = 2.0          # длина 1 верёвки
L2_val = 2.0          # длина 2 верёвки

theta1_0 = 8.0        # начальный угол первого маятника, радианы
theta2_0 = 40.0        # начальный угол второго маятника, радианы

omega1_0 = 0.0        # начальная w 1
omega2_0 = 0.0        # начальная w 2

g_val = 9.81

simulation_time = 40  # продолжительность физической симуляции
fps = 60               # FPS итоговой анимации


t = sm.symbols("t")

m_1, m_2, g = sm.symbols("m_1 m_2 g",positive=True)
L_1, L_2 = sm.symbols("L_1 L_2", positive=True)

the1 = sm.Function("theta_1")(t)
the2 = sm.Function("theta_2")(t)

x1 = L_1 * sm.sin(the1)
y1 = -L_1 * sm.cos(the1)

x2 = x1 + L_2 * sm.sin(the2)
y2 = y1 - L_2 * sm.cos(the2)


the1_d = sm.diff(the1, t)
the1_dd = sm.diff(the1_d, t)

the2_d = sm.diff(the2, t)
the2_dd = sm.diff(the2_d, t)

x1_d = sm.diff(x1, t)
y1_d = sm.diff(y1, t)

x2_d = sm.diff(x2, t)
y2_d = sm.diff(y2, t)


T1 = sm.Rational(1, 2) * m_1 * (x1_d**2 + y1_d**2)
T2 = sm.Rational(1, 2) * m_2 * (x2_d**2 + y2_d**2)

V1 = m_1 * g * y1
V2 = m_2 * g * y2

Lagrangian = T1 + T2 - (V1 + V2)


LE1 = (sm.diff(sm.diff(Lagrangian, the1_d), t)- sm.diff(Lagrangian, the1))
LE2 = (sm.diff(sm.diff(Lagrangian, the2_d), t)- sm.diff(Lagrangian, the2))

LE1 = sm.simplify(LE1)
LE2 = sm.simplify(LE2)

solutions = sm.solve( [LE1, LE2],[the1_dd, the2_dd],simplify=False)

theta1_dd_expr = solutions[the1_dd]
theta2_dd_expr = solutions[the2_dd]


LEF1 = sm.lambdify((the1,the2,the1_d,the2_d,t,m_1,m_2,L_1,L_2,g),theta1_dd_expr,"numpy")
LEF2 = sm.lambdify((the1,the2,the1_d,the2_d,t,m_1,m_2,L_1,L_2,g),theta2_dd_expr,"numpy")

def system_of_odes(y, t, m_1, m_2, L_1, L_2, g):
    theta1, theta1_d, theta2, theta2_d = y
    theta1_dd = LEF1(theta1,theta2,theta1_d,theta2_d,t,m_1,m_2,L_1,L_2,g)
    theta2_dd = LEF2(theta1, theta2, theta1_d, theta2_d, t, m_1, m_2, L_1, L_2, g)

    return [theta1_d,theta1_dd,theta2_d,theta2_dd]

initial_conditions = [theta1_0,omega1_0,theta2_0, omega2_0]

time_points = np.linspace(0,simulation_time,int(simulation_time * fps) + 1)

solution = odeint(system_of_odes,initial_conditions,time_points,args=(m1_val,m2_val,L1_val,L2_val,g_val),rtol=1e-9,atol=1e-9)

theta1_sol = solution[:, 0]
theta1_d_sol = solution[:, 1]

theta2_sol = solution[:, 2]
theta2_d_sol = solution[:, 3]

x1_pendulum = L1_val * np.sin(theta1_sol)
y1_pendulum = -L1_val * np.cos(theta1_sol)

x2_pendulum = (x1_pendulum+ L2_val * np.sin(theta2_sol))

y2_pendulum = (y1_pendulum- L2_val * np.cos(theta2_sol))

class DoublePendulum(Scene):

    def construct(self):
        total_length = L1_val + L2_val
        scale = 3.5 / total_length
        pivot = UP * 2.5

        def to_manim(x, y):
            return pivot + np.array([x * scale, y * scale, 0])

        pivot_dot = Dot(pivot, radius=0.08, color=WHITE)

        p1_start = to_manim(x1_pendulum[0], y1_pendulum[0])
        p2_start = to_manim(x2_pendulum[0], y2_pendulum[0])

        rod1 = Line(pivot, p1_start, color=WHITE, stroke_width=5)
        rod2 = Line(p1_start, p2_start, color=WHITE, stroke_width=5)

        bob1_radius = 0.13 + 0.05 * np.sqrt(m1_val)
        bob2_radius = 0.13 + 0.05 * np.sqrt(m2_val)

        bob1 = Dot(p1_start, radius=bob1_radius, color=BLUE)
        bob2 = Dot(p2_start, radius=bob2_radius, color=RED)

        trace = VMobject(stroke_color=RED, stroke_width=2, stroke_opacity=0.5)
        trace.set_points_as_corners([p2_start])

        pendulum_group = VGroup(rod1, rod2, bob1, bob2)

        self.add(pivot_dot, pendulum_group, trace)

        def update_pendulum(mob, dt):
            current_time = self.renderer.time
            sim_t = current_time % simulation_time

            index = np.searchsorted(time_points, sim_t)
            index = min(index, len(time_points) - 1)

            p1 = to_manim(x1_pendulum[index], y1_pendulum[index])
            p2 = to_manim(x2_pendulum[index], y2_pendulum[index])

            rod1.put_start_and_end_on(pivot, p1)
            rod2.put_start_and_end_on(p1, p2)

            bob1.move_to(p1)
            bob2.move_to(p2)

            trace_points = [to_manim(x2_pendulum[i], y2_pendulum[i]) for i in range(max(0, index - 500), index + 1)]

            if len(trace_points) > 1:
                trace.set_points_as_corners(trace_points)

        pendulum_group.add_updater(update_pendulum)

        self.wait(simulation_time)

        pendulum_group.remove_updater(update_pendulum)

