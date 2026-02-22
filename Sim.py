import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ===============================
# Parameters
# ===============================
# กำหนดค่าพารามิเตอร์ทางกายภาพของระบบ ได้แก่ มวล รัศมีล้อ ความยาวแท่ง และความเร่งโน้มถ่วงโลก
# ซึ่งเป็นค่าคงที่ที่ใช้ในสมการการเคลื่อนที่ที่ได้จากวิธีลากรางจ์ครับอาจารย์
m = 1.0
r = 0.5
l = 2.0
g = 9.81

# ===============================
# Dynamics
# ===============================
# ฟังก์ชันนี้ใช้คำนวณสมการการเคลื่อนที่ของระบบในรูปแบบ state-space
# โดย state vector ประกอบด้วย [theta, theta_dot, phi, phi_dot]
# ซึ่งสมการถูกพัฒนามาจาก Euler-Lagrange Equation ที่ derive มาก่อนหน้านี้ครับอาจารย์
def dynamics(t, x):
    
    # แยกตัวแปรสถานะออกจากเวกเตอร์ state
    theta, theta_dot, phi, phi_dot = x
    
    # นิยาม Mass matrix (Inertia matrix) ตามที่ได้จากการหา Lagrangian ของระบบ
    # โดย matrix นี้แสดงความสัมพันธ์ระหว่าง generalized acceleration กับ generalized forces ครับอาจารย์
    M11 = m * r**2 * (5 + 4*np.cos(theta))
    M12 = m * r * l * (np.cos(theta + phi) + np.cos(phi))
    M22 = m * l**2

    M = np.array([[M11, M12],
                  [M12, M22]])

    # นิยาม nonlinear terms และ gravity terms ที่ย้ายมาอยู่ฝั่งขวาของสมการครับผม
    b1 = (
        2*m*r**2*theta_dot**2*np.sin(theta)
        + m*r*l*phi_dot**2*(np.sin(theta+phi)+np.sin(phi))
        + 2*m*g*r*np.sin(theta)
    )

    b2 = (
        m*r*l*theta_dot**2*np.sin(theta+phi)
        - m*g*l*np.sin(phi)
    )

    # ใช้ numpy linear solver ซึ่งเทียบเท่ากับการ inverse matrix ทางคณิตศาสตร์ครับอาจารย์
    theta_ddot, phi_ddot = np.linalg.solve(M, [b1, b2])

    # คืนค่า state derivative เพื่อใช้ใน numerical integration
    return np.array([theta_dot, theta_ddot, phi_dot, phi_ddot])


# ฟังก์ชันนี้เป็นการทำ Numerical Integration ด้วยวิธี Runge-Kutta Order 4 (RK4)
# ซึ่งเป็นวิธีที่มีความแม่นยำสูงกว่าวิธี Euler ตามที่เรียนในสไลด์ Numerical Integration ครับอาจารย์
def rk4_step(f, t, x, dt):
    
    # คำนวณ slope 4 ครั้งตามสูตร RK4
    k1 = f(t, x)
    k2 = f(t + dt/2, x + dt/2*k1)
    k3 = f(t + dt/2, x + dt/2*k2)
    k4 = f(t + dt,   x + dt*k3)
    
    # รวมผล slope เพื่อประมาณค่า state ใหม่ในเวลาถัดไป
    return x + dt/6*(k1 + 2*k2 + 2*k3 + k4)


# ===============================
# Simulation
# ===============================
# กำหนด time step และเวลาจำลองทั้งหมดของระบบ
# ค่า dt เล็กจะทำให้ผลลัพธ์มีความแม่นยำมากขึ้นตามหลัก numerical integration  ครับอาจารย์
dt = 0.03
t_end = 10
time = np.arange(0, t_end, dt)

# สร้าง matrix สำหรับเก็บค่าผลลัพธ์ state ตลอดเวลา
x = np.zeros((len(time), 4))

# กำหนด initial condition ของระบบในรูป radian
x[0] = [np.deg2rad(150), 1.0, np.deg2rad(90), 1.0]

# ทำการ integrate สมการการเคลื่อนที่ด้วย RK4 ในแต่ละ time step
for i in range(len(time)-1):
    x[i+1] = rk4_step(dynamics, time[i], x[i], dt)

# แยกค่ามุมออกมาเพื่อใช้วิเคราะห์และ plot กราฟ
theta = x[:,0]
phi   = x[:,2]

# ===============================
# Energy Calculation 
# ===============================

theta_dot = x[:,1]
phi_dot   = x[:,3]

T = np.zeros(len(time))
V = np.zeros(len(time))
L = np.zeros(len(time))

for i in range(len(time)):

    th  = theta[i]
    ph  = phi[i]
    thd = theta_dot[i]
    phd = phi_dot[i]

    # Mass matrix
    M11 = m * r**2 * (5 + 4*np.cos(th))
    M12 = m * r * l * (np.cos(th + ph) + np.cos(ph))
    M22 = m * l**2

    M = np.array([[M11, M12],
                  [M12, M22]])

    qdot = np.array([thd, phd])

    # Kinetic Energy
    T[i] = 0.5 * qdot @ M @ qdot
    # ----- Geometry with correct reference -----

    xc = r * th
    yc = r

    
    px = xc + r*np.sin(th)
    py = yc + r*np.cos(th)


    rod_angle = -np.pi/2 + ph

    mx = px + l*np.cos(rod_angle)
    my = py + l*np.sin(rod_angle)

    # Potential energy
    V[i] = 2*m*g*r*np.cos(th) - m*g*l*np.cos(ph)

    L[i] = T[i] - V[i]


# ===============================
# Animation 
# ===============================
# คำนวณตำแหน่งศูนย์กลางล้อจาก rolling without slipping constraint
# ซึ่งให้ความสัมพันธ์ x = r*theta ครับอาจารย์
x_center = r * theta        
y_center = np.full_like(theta, r)

# สร้าง figure สำหรับ animation
fig, ax = plt.subplots(figsize=(8,4))
ax.set_aspect('equal')
ax.set_xlim(-2, 6)
ax.set_ylim(-1.5, 2)
ax.set_title("660610815 Rolling Disk with Dumbbell")

# วาดพื้น
ax.plot([-10,10], [0,0], 'k') 

# สร้าง object สำหรับวาดชิ้นส่วนระบบ
wheel, = ax.plot([], [], 'b', lw=2)
spoke, = ax.plot([], [], 'k', lw=2)
rod,   = ax.plot([], [], 'r', lw=3)

m0, = ax.plot([], [], 'go', ms=8) 
m1, = ax.plot([], [], 'ro', ms=8)  
m2, = ax.plot([], [], 'ko', ms=8) 

# สร้างรูปวงกลมของล้อ
circle = np.linspace(0, 2*np.pi, 200)


# ฟังก์ชัน update ใช้สำหรับอัปเดตตำแหน่งทุก frame ของ animation
def update(i):

    xc = x_center[i]
    yc = y_center[i]

    th = theta[i]
    ph = phi[i]

    psi = np.pi/2 - th

    wheel.set_data(
        xc + r*np.cos(circle),
        yc + r*np.sin(circle)
    )

    sx = xc + r*np.cos(psi)
    sy = yc + r*np.sin(psi)
    spoke.set_data([xc, sx], [yc, sy])

    # pivot
    px = xc + r*np.sin(th)
    py = yc + r*np.cos(th)

    rod_angle = -np.pi/2 + ph

    mx = px + l*np.cos(rod_angle)
    my = py + l*np.sin(rod_angle)

    rod.set_data([px, mx], [py, my])

    m0.set_data([px], [py])
    m1.set_data([mx], [my])
    m2.set_data([xc], [yc])

    return wheel, spoke, rod, m0, m1, m2



# สร้าง animation object
ani = FuncAnimation(
    fig, update,
    frames=len(time),
    interval=20,
    blit=True
)

# แปลงหน่วยจาก radian เป็น degree เพื่อให้อ่านค่าได้ง่ายขึ้นครับอาจารย์
theta_deg = np.rad2deg(theta)
phi_deg   = np.rad2deg(phi)

# วาดกราฟเปรียบเทียบมุมและความเร็วเชิงมุมกับเวลา รวมถึงกราฟพลังงานและลากรางจ์ครับอาจารย์
plt.figure()
plt.plot(time, theta_dot, label=r'$\dot{\theta}$ (rad/s)')
plt.plot(time, phi_dot, label=r'$\dot{\phi}$ (rad/s)')
plt.xlabel("Time (s)")
plt.ylabel("Angular Velocity")
plt.title("Angular Velocity compared to Time")
plt.legend()
plt.grid()


plt.figure()
plt.plot(time, theta_deg, label=r'$\theta$ (deg)')
plt.plot(time, phi_deg, label=r'$\phi$ (deg)')
plt.xlabel("Time (s)")
plt.ylabel("Angle (deg)")
plt.title("Angular Position compared to Time")
plt.legend()
plt.grid()

plt.figure()
plt.plot(time, T, label="Kinetic Energy (T)")
plt.plot(time, V, label="Potential Energy (V)")
plt.plot(time, T+V, label="Total Energy (T+V)")
plt.xlabel("Time (s)")
plt.ylabel("Energy")
plt.title("Energy of System")
plt.legend()
plt.grid()

plt.figure()
plt.plot(time, L, label="Lagrangian (L = T - V)")
plt.xlabel("Time (s)")
plt.ylabel("L")
plt.title("Lagrangian")
plt.legend()
plt.grid()

# แสดงผลทั้งหมด
plt.show()
