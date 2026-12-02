import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.spatial.transform import Rotation


# 奖励与终态判定语义版本；修改 _reward/_is_landed/_is_crashed 的含义时需递增。
REWARD_VERSION = 1

# 触地速度模长上限 (m/s)：触地（y <= H/2）时 v >= 该值判 crash，v < 该值才可能判 landing。
# 注意 v 是 np.hypot(vx, vy) 的合速度，不是分量——两个分量各自小于该值仍可能超限。
# 提取为模块常量供 inference 复用，数值与原字面量一致，判定语义未变（故不递增 REWARD_VERSION）。
LANDING_SPEED_LIMIT = 15.0

# 触地姿态角 / 角速度上限 (rad)：同为触地（y <= H/2）类判定条款。
# 同样从 _is_landed/_is_crashed 内的字面量 np.deg2rad(10) 等价提取，供 inference 的
# 余量清单复用，判定语义未变（故不递增 REWARD_VERSION）。
LANDING_THETA_LIMIT = np.deg2rad(10)      # 箭体倾角上限
LANDING_VTHETA_LIMIT = np.deg2rad(10)     # 箭体角速度上限


def pose_matrix(tx=0, ty=0, rz=0):
    """生成 2D 齐次变换矩阵：平移(tx,ty) + 绕 z 轴旋转(rz)"""
    T = np.eye(4)
    T[:2, 3] = [tx, ty] # 平移
    Rot = np.eye(4)     # 只取 2×2 旋转部分
    Rot[:2, :2] = Rotation.from_euler('z', rz).as_matrix()[:2, :2]  
    return T @ Rot


class Rocket(object):
    """
    火箭着陆/悬停环境（2D简化版）
    使用物理模型模拟火箭运动，支持离散动作空间（推力大小×喷嘴角度）
    目标：成功着陆在指定区域（速度低、姿态接近垂直）
    """
    def __init__(self, max_steps, x_weight=0.1):
        self.g = 9.8           # 重力加速度 (m/s²)
        self.H = 50            # 火箭高度 (米)
        self.I = self.H**2/12  # 转动惯量（细长杆近似）
        self.dt = 0.05         # 时间步长 (秒)

        # 仿真环境坐标范围
        self.x_min, self.x_max, self.y_min, self.y_max = -300, 300, -30, 570

        # 目标着陆点（世界坐标原点附近）位置和范围
        self.target_x, self.target_y, self.target_r = 0, self.H/2.0, 50
        
        self.already_landing = False
        self.already_crash = False
        self.already_timeout = False
        
        self.max_steps = max_steps # 最大步数（超时即结束）
        self.step_id = 0           # 当前步数

        # 横向稠密奖励权重：从 _reward() 的字面量 0.1 等价提取，默认值与既往实现逐位一致。
        # 只改塑形权重、不改环境转移与终态判定条款，故 REWARD_VERSION 仍为 1；
        # 进 cfg 的缘由与 F1 消融臂取值 0.3 见 doc §9。
        self.x_weight = x_weight

        # 初始化状态、动作表
        self.state = self._random_state()
        self.action_table = [[f*self.g, np.deg2rad(v)] for f in [0.2,1,2]
                                                       for v in [-30,0,30]]
        self.state_dims = 8    # 状态向量维度
        self.action_dims = len(self.action_table)
        self.aspect = (self.x_max - self.x_min) / (self.y_max - self.y_min)
        self.state_buffer = []
        self.latest_state = self.state.copy()
        self.state_scale = np.array([
            (self.x_max - self.x_min) / 2,   # 质心水平位置 x
            (self.y_max - self.y_min) / 2,   # 质心竖直位置 y
            100.0,                           # 火箭水平速度 vx
            100.0,                           # 火箭竖直速度 vy
            np.pi,                           # 箭体角度 theta
            np.deg2rad(180),                 # 箭体角速度 vtheta
            self.max_steps,                  # 当前步数 t
            np.deg2rad(30),                  # 推力矢量角/喷嘴偏转角 phi
        ], dtype=np.float32)

    def reset(self):
        """重置环境到随机初始状态"""
        self.state = self._random_state()
        self.state_buffer = []
        self.latest_state = self.state.copy()
        self.step_id = 0
        self.already_landing = False
        self.already_crash = False
        self.already_timeout = False
        return self._flatten(self.state)

    def _random_state(self):
        """生成随机初始状态（偏离中心，有初始下落速度和倾斜）"""
        x_range = self.x_max - self.x_min
        y_range = self.y_max - self.y_min
        xc = (self.x_max + self.x_min) / 2.0
        yc = (self.y_max + self.y_min) / 2.0
        x = random.uniform(xc - x_range/4.0, xc + x_range/4.0)
        y = yc + 0.4*y_range
        theta = np.deg2rad(-85 if x<=0 else 85)
        state = {'x': x, 'y': y, 
                 'vx': 0, 'vy': -50,
                 'theta': theta, 
                 'vtheta': 0, 
                 'phi': 0, 
                 'f': 0, 
                 'step_id': 0}
        return state

    def _is_crashed(self, state):
        """判断是否撞毁（超出边界、着陆速度过快、偏离目标、姿态不稳）"""
        x, y, theta = state['x'], state['y'], state['theta']
        vx, vy, vtheta = state['vx'], state['vy'], state['vtheta']
        v = np.hypot(vx, vy)
        # 越界（水平 x / 高度 y） 或 触地失败（速度快 / 偏离目标 / 姿态角或角速度过大）
        return (y >= self.y_max - self.H/2) \
                or (x <= self.x_min) or (x >= self.x_max) \
                or (y <= self.H/2 and v >= LANDING_SPEED_LIMIT) \
                or (y <= self.H/2 and abs(x) >= self.target_r) \
                or (y <= self.H/2 and abs(theta) >= LANDING_THETA_LIMIT) \
                or (y <= self.H/2 and abs(vtheta) >= LANDING_VTHETA_LIMIT)

    def _is_landed(self, state):
        """判断是否成功着陆（速度低、在目标区内、姿态接近垂直）"""
        x, y, theta = state['x'], state['y'], state['theta']
        vx, vy, vtheta = state['vx'], state['vy'], state['vtheta']
        v = np.hypot(vx, vy)
        # 触地 & 速度小 & 在目标范围内 & 角度小（竖直）& 角速度小
        return (y <= self.H/2) and (v < LANDING_SPEED_LIMIT) \
               and (abs(x) < self.target_r) \
               and (abs(theta) < LANDING_THETA_LIMIT) \
               and (abs(vtheta) < LANDING_VTHETA_LIMIT)

    def touchdown_report(self, state=None):
        """触地类判定条款的余量清单（只供复盘打印，不参与判定与环境转移）。

        返回 {'touchdown': 是否已触地, 'clauses': [(标签, 实测值, 阈值, 是否满足), ...]}，
        实测值与阈值均取展示友好的度 / 米 / 米每秒。四条条款与 _is_landed/_is_crashed
        共用同一批模块常量，因此打印口径不会与判定口径漂移；越界类条款（x/y 飞出仿真
        范围）不在此列，直接看 x、y 即可。
        """
        s = self.state if state is None else state
        v = float(np.hypot(s['vx'], s['vy']))
        theta = abs(float(np.rad2deg(s['theta'])))
        vtheta = abs(float(np.rad2deg(s['vtheta'])))
        x_off = abs(float(s['x']))
        theta_limit = float(np.rad2deg(LANDING_THETA_LIMIT))
        vtheta_limit = float(np.rad2deg(LANDING_VTHETA_LIMIT))
        return {
            'touchdown': s['y'] <= self.H / 2,
            'clauses': [
                ('v', v, LANDING_SPEED_LIMIT, v < LANDING_SPEED_LIMIT),
                ('theta', theta, theta_limit, theta < theta_limit),
                ('vtheta', vtheta, vtheta_limit, vtheta < vtheta_limit),
                ('x', x_off, float(self.target_r), x_off < self.target_r),
            ],
        }

    def _reward(self, state):
        """计算奖励：基础（距离+姿态奖励）+ 终态（着陆/撞毁奖励）"""
        x_range = self.x_max - self.x_min
        y_range = self.y_max - self.y_min

        # 距离奖励（越接近目标越好）；x 通道权重由 self.x_weight 控制（原字面量 0.1），
        # y 通道 0.05 有意保持写死：F1 的单变量只动横向（doc §9.2）
        dist_normx = 2*abs(state['x'] - self.target_x) / x_range
        dist_normy = 2*abs(state['y'] - self.target_y) / y_range
        dist_reward = self.x_weight*(1.0 - dist_normx) + 0.05*(1.0-dist_normy)

        # 姿态奖励（越接近垂直越好）
        theta = state['theta']
        if abs(theta) <= np.pi / 6.0:
            pose_reward = 0.1
        else:
            pose_reward = abs(theta) / (0.5*np.pi)
            pose_reward = 0.1 * (1.0 - pose_reward)

        # 基础奖励
        reward = dist_reward + pose_reward

        # 终态奖励（着陆/撞毁时乘以剩余步数，鼓励早结束）
        v = np.hypot(state['vx'], state['vy'])
        # remain 下限截断到 1：step_id 在 step() 中先自增再进入本函数，
        # 若恰在第 max_steps 步终结（超时、或最后一步着陆/撞毁），remain=0 会把
        # 终态奖励整体归零（着陆 bonus 一并丢失）。截断只影响该边界情形，
        # 正常早终止的 episode 奖励逐位不变，与已训检查点完全兼容。
        remain = max(self.max_steps - self.step_id, 1)
        if self.already_crash or self.already_timeout:
            reward = (reward + 5*np.exp(-1*v/10.)) * remain
        if self.already_landing:
            reward = (   1.0 + 5*np.exp(-1*v/10.)) * remain
        return reward

    def step(self, action):
        """执行一步动作"""
        x, y = self.state['x'], self.state['y'] 
        vx, vy = self.state['vx'], self.state['vy']
        theta, vtheta = self.state['theta'], self.state['vtheta']
        phi = self.state['phi']

        f, vphi = self.action_table[action] # 更新推力加速度和喷嘴角速度

        # 推力分解（引擎坐标系 -> 火箭坐标系 -> 世界坐标系）
        ft, fr = -f*np.sin(phi), f*np.cos(phi) # fs, fn
        fx = ft*np.cos(theta) - fr*np.sin(theta)
        fy = ft*np.sin(theta) + fr*np.cos(theta)
        
        # 简化的空气阻力（下落速度 50 m/s 时阻力 = 重力）
        rho = 0.004
        v = np.hypot(vx, vy)
        # 火箭加速度（欧拉积分）
        # -rho*v*vx / -rho*v*vy 空气阻力加速度（= 空气阻力/火箭质量）在 x 和 y 方向的分量
        ax, ay = fx-rho*v*vx, fy-self.g-rho*v*vy
        atheta = ft*self.H/2 / self.I

        # 欧拉积分更新状态（二阶精度）
        self.step_id += 1 # 注意：自增先于 _reward，remain=0 的边界已在 _reward 中截断处理
        x_new = x + vx*self.dt + 0.5 * ax * (self.dt**2)
        y_new = y + vy*self.dt + 0.5 * ay * (self.dt**2)
        vx_new, vy_new = vx + ax * self.dt, vy + ay * self.dt
        # TODO 后续验证是否需要进行角度 wrap，若不 wrap，theta 可累积超过 ±π，导致火箭在空中翻转多圈仍可着陆。
        theta_new = theta + vtheta*self.dt + 0.5 * atheta * (self.dt**2)
        vtheta_new = vtheta + atheta * self.dt
        phi = np.clip(phi + self.dt*vphi, -np.deg2rad(20), np.deg2rad(20))

        self.state = {
            'x': x_new, 'y': y_new, 
            'vx': vx_new, 'vy': vy_new,
            'theta': theta_new, 'vtheta': vtheta_new,
            'phi': phi, 
            'f': f,
            'step_id': self.step_id
        }
        self.state_buffer.append(self.state)
        self.latest_state = self.state.copy()

        self.already_landing = self._is_landed(self.state)
        self.already_crash = self._is_crashed(self.state)
        # 超时：步数用尽仍未着陆也未撞毁（此前无任何终态信号，悬停反而成为次优结局）
        self.already_timeout = not (self.already_landing or self.already_crash) \
                               and self.step_id >= self.max_steps
        reward = self._reward(self.state)

        done = self.already_crash or self.already_landing or self.already_timeout

        return self._flatten(self.state), reward, done

    def _flatten(self, state):
        """
        将除去推力的状态字典展平为向量并归一化
        """
        x = [state['x'], state['y'], 
             state['vx'], state['vy'],
             state['theta'], state['vtheta'], 
             state['step_id'], 
             state['phi']]
        x = np.array(x, dtype=np.float32)
        x = x / self.state_scale
        return x
    
    def render(self, wait_time=1, fig=None, ax=None):
        """使用 matplotlib 渲染当前状态（目标、轨迹、火箭、火焰、文字信息）"""
        if fig is None:
            fig, ax = plt.subplots()

        ax.clear()
        ax.set_aspect(self.aspect)
        ax.set_xlim(self.x_min, self.x_max)
        ax.set_ylim(self.y_min, self.y_max)
        ax.set_facecolor('#8d8df2')
    
        self._plot_target(ax)
        self._plot_rocket_and_flame(ax)
        self._plot_trajectory(ax)
        self._plot_text(ax)
        
        ax.set_title(
            f"Time: {self.step_id * self.dt:.2f}s | Steps: {self.step_id}")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.pause(wait_time / 1000.0)

        return fig, ax
        
    def _plot_target(self, ax):
        """绘制着陆目标区域（椭圆+十字）"""
        r = self.target_r
        circle = patches.Ellipse((0, 0), width=2*r, height=r/2, 
                                 edgecolor='white', lw=2, alpha=0.8)
        ax.add_patch(circle)
        ax.plot([[-r/3, 0], [r/3, 0]], [[0, -r/6], [0, r/6]], 'w-', lw=1.5)
        
    def _plot_rocket_and_flame(self, ax):
        """绘制火箭主体和引擎火焰"""
        polys = self._polygons()
        for poly in polys['rocket'] + polys['engine']:
            patch = patches.Polygon(poly['pts'], facecolor=poly['color'])
            ax.add_patch(patch)

    def _plot_trajectory(self, ax):
        """绘制历史轨迹（红色细线）"""
        if len(self.state_buffer) < 2: 
            return
        xy = np.array([(s['x'], s['y']) for s in self.state_buffer])
        ax.plot(*xy.T, 'r-', lw=1.2, alpha=0.7)
    
    def _plot_text(self, ax):
        """在左上角显示状态信息"""
        x, y = self.state['x'], self.state['y']
        vx, vy = self.state['vx'], self.state['vy']
        theta_deg = np.rad2deg(self.state['theta'])
        vtheta_deg = np.rad2deg(self.state['vtheta'])
    
        text = (
            f"x,y: {x:.1f}, {y:.1f} m\n"
            f"vx,vy: {vx:.1f}, {vy:.1f} m/s\n"
            r"$\theta$: " + f"{theta_deg:+4.1f}°, " + \
            r"$\omega$: " + f"{vtheta_deg:+4.1f}°/s"
        )
        ax.text(0.02, 0.98, text, transform=ax.transAxes, va='top',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'),
                fontsize=9)
        
    def _polygons(self):
        """生成火箭和火焰的多边形点（本地坐标系），最后变换到世界坐标"""
        polys = {'rocket': [], 'engine': []}

        H, W = self.H, self.H / 2.6

        # 火箭主体（左右两半）
        pts = np.array([[0.0000,  0.5007], [0.0313,  0.4924],
                        [0.0625,  0.4814], [0.1146,  0.4388],
                        [0.1528,  0.3934], [0.2326,  0.2380],
                        [0.2326, -0.4993], [0.0000, -0.4993]])
        polys['rocket'].append({'pts': pts*[ W, H], 'color': (0.9, 0.9, 0.9)})
        polys['rocket'].append({'pts': pts*[-W, H], 'color': (0.8, 0.8, 0.8)})

        # 上翼
        pts = np.array([[0.1597,  0.3934], [0.3785,  0.3040],
                        [0.3785,  0.2352], [0.2292,  0.2366]])
        polys['rocket'].append({'pts': pts*[ W, H], 'color': (0.2, 0.2, 0.2)})
        polys['rocket'].append({'pts': pts*[-W, H], 'color': (0.2, 0.2, 0.2)})

        # 下翼
        pts = np.array([[0.2326, -0.1637], [0.4549, -0.3356],
                        [0.4549, -0.4856], [0.2639, -0.4856]])
        polys['rocket'].append({'pts': pts*[ W, H], 'color': (0.4, 0.4, 0.4)})
        polys['rocket'].append({'pts': pts*[-W, H], 'color': (0.4, 0.4, 0.4)})

        # 引擎火焰（根据推力大小分级）
        f, phi = self.state['f'], self.state['phi']
        c, s = np.cos(phi), np.sin(phi)
        dl = self.H / 30
        for n, thresh in enumerate([0, 0.5, 1.5]):
            if f > thresh*self.g:
                size = (n+1)*dl/2
                center= [4*(n+1)*dl*s, -H/2-4*(n+1)*dl*c]
                pts = np.array([[-1,1], [1,1], [1,-1], [-1,-1]])*size + center
                polys['engine'].append({'pts': pts, 'color': (1, 1, 1)})

        # 坐标变换：本地 -> 世界（平移 + 旋转）
        for poly in polys['rocket'] + polys['engine']:
            M = pose_matrix(tx=self.state['x'],
                            ty=self.state['y'],
                            rz=self.state['theta'])
            pts = np.array(poly['pts'])
            pts = np.concatenate([pts, np.ones_like(pts)], axis=-1)
            pts = np.matmul(M, pts.T).T
            poly['pts'] = pts[:, 0:2]

        return polys
