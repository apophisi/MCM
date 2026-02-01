# 建筑能耗与光环境仿真模型文档

## 1. 模型总述 (Overview)
该项目实现了一个物理驱动的建筑房间热环境与能耗仿真器。其核心逻辑是通过计算太阳在天空中的位置，结合窗户和遮阳构件（悬挑、侧翼）的几何关系，计算透过窗户进入室内的太阳辐射热益。该热益与室外气温、人员散热等作为输入，驱动一个 R-C（热阻-热容）热网络模型，动态模拟室内温度变化，并根据恒温器逻辑计算维持设定温度所需的 HVAC（暖通空调）能耗（制冷与采暖）。

## 2. 脚本功能与函数详解

### 2.1 solar_vector.py - 太阳向量计算模块
**物理模型**：基于天文学公式计算特定时间、地点的太阳位置。坐标系定义为：X轴指向正南，Y轴指向正东，Z轴指向天顶。

**主要函数**：
*   `calculate_solar_parameters(dt, longitude, std_meridian)`:
    *   **作用**：根据日期时间 `dt`、经度 `longitude` 和标准子午线 `std_meridian`，计算太阳赤纬角 ($\delta$, delta) 和太阳时角 ($\omega$, omega)。
    *   **物理细节**：包含均时差（Equation of Time）校正和真太阳时计算。
*   `get_solar_unit_vector(phi, delta, omega)`:
    *   **作用**：将纬度 `phi`、赤纬角 `delta` 和时角 `omega` 转换为本地坐标系下的太阳单位向量 $(n_x, n_y, n_z)$。
    *   **输出**：返回指向太阳的单位向量。

### 2.2 `shadow_calculator.py` - 遮阳与辐射计算模块
**物理模型**：
1.  **遮阳几何**：利用 `shapely` 库进行2D多边形几何运算。将三维的遮阳板（上部的悬挑、左右的侧翼）沿太阳光线方向投影到窗户所在的平面，计算阴影面积。
2.  **辐射模型**：
    *   直射辐射 ($P_{direct}$)：考虑入射角余弦 ($\cos\theta$) 和被遮挡后的受光面积。
    *   散射辐射 ($P_{diffuse}$)：采用各向同性天空模型，利用角系数（View Factor）计算窗户主要对天空的可见度，以扣除遮阳板的遮挡影响。

**主要函数**：
*   `calculate_shadow_area(dt, longitude, std_meridian, latitude_deg, window_dims, shade_dims)`:
    *   **作用**：计算在给定时刻，由遮阳构件投射在窗户玻璃上的阴影面积。
    *   **原理**：将悬挑和侧翼的顶点沿太阳光线反向投影到窗户平面，生成遮挡多边形，求其与窗户矩形的交集面积。
*   `get_f_perp_common_edge(L, W1, W2)`:
    *   **作用**：计算两个共享一条边且互相垂直的矩形表面之间的角系数（View Factor），使用 Howell 积分公式。
*   `calculate_view_factor_sky(window_dims, shade_dims)`:
    *   **作用**：计算窗户对天空的角系数 $F_{sky}$。
    *   **公式**：$F_{sky} = 0.5 - F_{obstructions}$ （假设垂直墙面原本看天空系数为0.5，减去被遮阳板遮挡的部分）。
*   `calculate_solar_power(dt, ...)`:
    *   **作用**：计算透过窗户的总太阳辐射功率 (W)。
    *   **公式**：$P_{total} = I_{DNI} \cdot \cos\theta \cdot A_{lit} + I_{DHI} \cdot A_{window} \cdot F_{sky}$。
    *   **输入**：DNI (直射法向辐射), DHI (散射水平辐射)。

### 2.3 `RC_simulator.py` - 建的热工模型模块
**物理模型**：
采用 **2R2C** (或类似变体) 热网络模型模拟房间热动态。
*   **节点**：$T_{in}$ (室内空气温度), $T_{w}$ (墙体/热质量温度)。
*   **热阻**：$R_{surf,out}$ (外墙表面热阻), $R_{w}$ (墙体导热热阻), $R_{surf,in}$ (内墙表面热阻), $R_{glass}$ (窗户传热热阻)。
*   **热容**：$C_w$ (墙体热容), $C_a$ (室内空气热容)。
*   **HVAC控制**：带有死区（hysteresis）的恒温器控制，模拟空调的启停行为，并包含“有人/无人”模式的温度设定点策略（Setback）。
*   **能效模型**：基于卡诺循环效率与固定损失因子的热泵功率计算模型。

**主要类与函数**：
*   `class RCParams`: 数据类，存储所有热阻、热容参数及空调设定温度（$T_{heat}, T_{cool}$）。
*   `rc_power(q_0, T_in, T_target, T_out, ...)`:
    *   **作用**：计算热泵移除或提供热量 $q_0$ 所需的电功率。考虑了室内外温差对COP（能效比）的影响。
*   `simulate_rc(...)`:
    *   **作用**：核心仿真循环。使用欧拉法（Euler method）在时间步长 `dt_s` 上积分微分方程。
    *   **逻辑**：
        1.  更新环境边界条件（$T_{out}, Q_{solar}, Q_{human}$）。
        2.  计算墙体温度 $T_w$ 的变化。
        3.  根据室内温度 $T_{in}$ 判断 HVAC 状态（制冷/制热/关闭），引入滞后环（Hysteresis）防止频繁启停。
        4.  支持根据占用情况（`occupied_fn`）切换舒适模式或节能（Setback）模式。
    *   **输出**：包含各时刻温度、HVAC热负荷、HVAC电耗的时间序列字典。
*   `integrate_energy_wh_trapz(power_W, dt_s)`:
    *   **作用**：利用梯形积分法将功率序列积分为能量（Wh）。

### 2.4 `run_pipeline.py` - 仿真流程控制模块
**物理模型**：
数据流管道：读取气象数据 -> 计算太阳辐射输入 -> 插值到仿真步长 -> 运行RC模型 -> 统计全年能耗指标。

**主要函数**：
*   `read_power_csv` / `build_weather_arrays`:
    *   **作用**：读取 NASA POWER 格式的气象 CSV 文件，提取时间、气温、DNI、DHI 并清洗数据。
*   `compute_solar_power_series`:
    *   **作用**：调用 `shadow_calculator` 对全年每小时的数据进行预计算，得到透过窗户的太阳辐射功率序列。
*   `interp_hourly_to_steps`:
    *   **作用**：将小时级（1h）的气象和辐射数据线性插值到仿真步长（如 600秒）。
*   `calculate_lighting_hours`:
    *   **作用**：根据透过窗户的太阳光功率评估自然采光是否充足，统计需要开灯的小时数。
*   `run_year(csv_path, lat, lon, w_dims, s_dims, ...)`:
    *   **作用**：针对单一设计方案（给定的窗户尺寸、遮阳尺寸、位置），运行全年的完整仿真。
    *   **流程**：
        1.  加载气象数据。
        2.  计算全年光热增益。
        3.  设置对应的人员作息热增益 ($Q_{human}$)。
        4.  初始化默认的 `RCParams`。
        5.  调用 `simulate_rc` 进行热模拟。
        6.  统计制冷、采暖电耗及开关次数。
    *   **输出**：包含 Heating (kWh), Cooling (kWh) 等关键指标的字典。
  
### 2.5 `objective/multi_objective_analysis.py` - 多目标优化与经济性分析模块
该模块对批量仿真结果（CSV格式）进行后处理，旨在同时最小化三个可能相互冲突的目标。

**优化目标 (Objectives)**：
1.  **总能耗 (Total Energy, kWh)**：
    *   定义：全年 `Heating_kWh_th` + `Cooling_kWh_th` 之和。
    *   意义：反映建筑运行阶段的碳排放和能源开销。
2.  **人工照明比率 (Lighting Ratio)**：
    *   定义：需要开启人工照明的小时数 / 总学校使用小时数。
    *   意义：作为室内光环境舒适度的代理指标。比率越低，说明天然采光越充足，视觉舒适度潜在越好（假设无眩光）。
3.  **等效年成本 (EAC - Equivalent Annual Cost, Yuan)**：
    *   定义：将遮阳装置的全生命周期成本分摊到每一年的成本。
    *   公式：$EAC = \frac{CAPEX \cdot r \cdot (1+r)^n}{(1+r)^n - 1} + OPEX$
        *   **CAPEX (初期投资)**：材料基价 $\times$ 总表面积 $\times$ 结构难度系数 + 固定安装费。其中结构难度系数随悬挑长度 ($h$) 非线性增长（指数 1.8），模拟长悬挑带来的结构加固成本。
        *   **OPEX (运营维护)**：年度清洗维护费用。
        *   **材料库**：内置 Aluminum, Steel+Glass, Wood, Concrete 四种材料的经济与物理属性（寿命 $n$、维护费、结构敏感度）。

**主要分析方法**：
*   **`calculate_shading_annual_cost(...)`**: 用于计算上述 EAC 指标的核心函数。
*   **`find_pareto_frontier(x, y, z)`**:
    *   筛选算法：遍历所有设计点，找出那些“没有任何其他点在所有目标上都比它更好”的解（非支配解）。
    *   支持 2D (能耗 vs 照明) 和 3D (能耗 vs 照明 vs 成本) 两种模式。
*   **加权优化 (Weighted Optimization)**：
    *   将三个目标进行 Min-Max 标准化 ($[0, 1]$)。
    *   采用固定权重计算综合得分：**50% 能耗 + 25% 照明 + 25% 成本**。
    *   找出综合得分最低的单一最优设计。
*   **可视化**：
    *   生成 Pareto 前沿散点图，直观展示各目标之间的权衡关系（Trade-offs）。


## 3. 数据文件

```
ls ..\resources\


    目录: D:\programs\mcm\resources


Mode                 LastWriteTime         Length Name
----                 -------------         ------ ----
-a----         2026/1/30     16:47         416648 POWER_Point_Hourly_20250101_20260101_025d78N_080d19W_LST.csv
-a----         2026/1/30     16:49         410793 POWER_Point_Hourly_20250101_20260101_060d17N_024d94E_LST.csv
```
分别是迈阿密和赫尔辛基的气象数据。