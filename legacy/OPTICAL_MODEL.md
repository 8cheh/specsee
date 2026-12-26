# 桌面反射与薄膜光谱模型（可视化版）

这是一个可调参数的起步模型，坐标约定如下：桌面为 `z=0`，竖直镜面位于 `y=0`，摄像头与物体都在 `y>0`；摄像头高于桌面，镜面下部覆盖薄膜。

## 运行

从仓库根目录安装旧模型所需依赖（`tmm>=0.2.0`、`matplotlib>=3.7`、`optiland==0.6.3`，以及交互平台共用的 `numpy>=1.24`）并运行：

```powershell
python -m pip install -e ".[legacy]"
python legacy/optical_model.py
```

（若只运行 `legacy/optical_model.py`，只需 `numpy`、`tmm` 和 `matplotlib`；运行 `legacy/optiland_scene.py` 还需要 `optiland==0.6.3`。）

默认读取仓库中的 `legacy/optical_model_input.json`（不存在时首次运行会创建）。修改相机、镜子、薄膜以及 `motion_start_xyz_mm` / `motion_end_xyz_mm` 后，再运行脚本即可更新结果；端点按 `[x_mm, y_mm, z_mm]` 指定，路径会等距采样，采样点数由 `motion_path_samples` 控制（至少 2 点，默认 9 点），两端点始终包含在内，因此可沿任意三维直线路径移动。靠近薄膜分界或镜边时可增加采样数，以便更细致地扫描可见性变化。旧版 `object_motion_min_x_mm` / `object_motion_max_x_mm` 会自动迁移成 y/z 固定的横向路径。也可以把另一份 JSON 配置路径作为命令行参数传入，例如 `python legacy/optical_model.py path/to/config.json`。

薄膜光谱范围由 `wavelength_start_nm`、`wavelength_end_nm` 和 `wavelength_step_nm` 控制，单位 nm；默认扫描 380–780 nm、步长 5 nm。网格始终包含起止波长，即使区间长度不能被步长整除，最后一个间隔会缩短到终点。窄光谱结构应相应减小步长；材料色散表超出数据波长范围时采用端点值延拓。

将 `camera_aperture_diameter_mm` 设为正值后，模型会用确定性的 Vogel 圆盘点列生成近似等面积瞳面样本，样本数由 `camera_aperture_samples` 控制（至少 4 点）；另以解析几何检查整个圆形孔径的最低 y 坐标，拒绝圆盘触碰或穿过镜面平面的配置。这比“中心一点加圆周点”等权更少偏重孔径边缘。每个物体路径点会报告命中薄膜、裸镜和未命中的比例；等权近似均匀照明下，可见射线的 TMM 光谱合成实际观测谱。设孔径为 `0` 时退化为针孔相机。

这是假设光瞳均匀照明的几何采样；当前仍未模拟渐晕、镜头像差、去马赛克和真实像素响应。

```json
{
  "camera_focal_length_mm": 12.0,
  "camera_sensor_width_mm": 6.4,
  "camera_sensor_height_mm": 4.8,
  "camera_resolution_x_px": 1920,
  "camera_resolution_y_px": 1080,
  "camera_look_at_xyz_mm": [0.0, 0.0, 200.0]
}
```

以上仅为格式示例，必须换成相机数据手册中的实际参数。

如果提供以上五个内参，模型会把物体的镜面虚像投影到传感器，报告毫米坐标、像素坐标、视场角及是否落在画幅内。`camera_look_at_xyz_mm` 可选，设为镜面上的 `[x, 0, z]` 瞄准点；省略时默认瞄准镜面中心。`camera_principal_point_x_px` / `camera_principal_point_y_px` 可选成对提供，省略时默认采用分辨率中心；自定义主点时分别报告左右/上下视场角，画幅判断依据最终像素坐标。可选 `camera_distortion_k1`–`k3` 与 `camera_distortion_p1`–`p2` 使用 Brown–Conrady 模型修正镜头径向和切向畸变，坐标约定为归一化传感器 x 向右、y 向下，与常见 OpenCV 标定系数一致；默认零系数，非零畸变需与完整相机内参一同提供。报告中的视场角是按未畸变针孔几何计算。缺少基础内参时不会伪造画面坐标。
运行后生成（位于 `legacy/optical_model_output/`）：

- `legacy/optical_model_output/system_geometry.png`：侧视光路、镜面正视分区和 xyz 三维视图，并标出孔径交点。
- `legacy/optical_model_output/thin_film_spectrum.png`：覆膜/裸镜对照光谱与孔径加权的实际观测谱；如果整条路径都没有镜面命中，会生成“未计算”占位图。
- `legacy/optical_model_output/thin_film_energy_budget.png`：参考轨迹点的整体反射、薄膜吸收和进入半无限基底的功率比例；整条路径无镜面命中时会生成占位图。
- `legacy/optical_model_output/film_spectrum.csv`：路径位置、镜面区域命中、物体表面分区占比、孔径观测反射谱；提供相机内参后还含传感器像素坐标和画幅标记。未命中镜面的轨迹位置仍会写入一行几何信息，光谱字段留空。未提供相机成像内参时，画幅覆盖率在报告中为 `null`、CSV 中留空、交互页显示“未计算”。
- `legacy/optical_model_output/optical_viewer.html`：离线交互页面，可沿物体轨迹查看镜面命中、孔径比例、物体表面覆盖、传感器像素路径、光谱和能量分配；无相机内参时传感器画幅会显示“未计算”。
- `legacy/optical_model_output/model_setup.json`：计算参数、孔径与物体表面统计、几何/光谱自检报告，以及各材料色散表的扫描范围覆盖情况；如果没有任何可见反射，光谱自检项标记为 `null`（未执行），不记作通过。

物体默认按中心点处理。配置 `object_width_mm` 与 `object_height_extent_mm` 后，模型会把正面矩形面片经平面镜反射映射到镜面平面，并解析裁切到镜宽、薄膜区和裸镜区，得到面积覆盖比例；有限孔径时对等面积瞳面样本等权平均。`object_surface_samples_x` 与 `object_surface_samples_z` 控制用于绘制命中分布和估计传感器画幅覆盖的代表点网格，不影响解析得到的薄膜/裸镜/镜外面积比例；这仍不替代物体 BRDF 或面元辐射积分。

## 当前模型

- 用平面镜虚像法求相机—镜面—物体的反射交点，扫描 xyz 三维直线路径的九个采样位置；镜头有限孔径使用配置的等面积瞳面样本，统计孔径和物体表面的区域覆盖比例。
- 用 `tmm` 计算 `空气 | 多层相干薄膜 | 半无限吸收镜面基底` 的光谱响应并对比裸镜；计算 s/p 偏振平均，支持膜层与基底的 `[波长nm, n, k]` 色散表；实际观测谱按孔径射线命中区域合成。
- 针孔投影可使用相机焦距、传感器尺寸、分辨率和可选镜面瞄准点，输出镜面虚像像素位置及画幅判断。
- 几何尺寸以 mm 表示，薄膜厚度与波长以 nm 表示；数值自检记录反射定律、分区比例和 TMM 能量平衡。

## 回归检查

在项目目录运行：

```powershell
python -m unittest discover -s tests -v
```

测试覆盖反射定律、针孔/有限孔径射线、孔径跨分区和未命中、物体表面覆盖网格、旧配置迁移、无效输入拒绝、薄膜与基底吸收分离、基底色散作用及 RGB 区域加权。

## 实际系统参数清单

以下数据用于将示例参数替换成实物数据。坐标约定：桌面 `z=0`，镜面 `y=0`，镜宽沿 `x`，镜高沿 `z`，物体和相机位于 `y>0`。

| 实测项目 | 配置字段 | 单位/格式 |
|---|---|---|
| 摄像头镜头中心相对镜面的位置 | `camera_x_mm`, `camera_y_mm`, `camera_height_mm` | mm；高度相对桌面 |
| 镜面宽、高与薄膜分界高度 | `mirror_width_mm`, `mirror_height_mm`, `film_boundary_height_mm` | mm；薄膜区按镜面下部 `z=0` 至分界高度建模 |
| 物体离镜距离、尺寸和运动轨迹 | `object_y_mm`, `object_width_mm`, `object_height_extent_mm`, `motion_start_xyz_mm`, `motion_end_xyz_mm` | mm；轨迹端点为 `[x,y,z]` |
| 镜头入瞳直径 | `camera_aperture_diameter_mm` | mm；缺少数据时设为 `0`，按针孔相机近似 |
| 相机焦距、传感器尺寸、分辨率、瞄准点、主点与镜头畸变 | `camera_focal_length_mm`, `camera_sensor_width_mm`, `camera_sensor_height_mm`, `camera_resolution_x_px`, `camera_resolution_y_px`, `camera_look_at_xyz_mm`, `camera_principal_point_x_px`, `camera_principal_point_y_px`, `camera_distortion_k1`, `camera_distortion_k2`, `camera_distortion_k3`, `camera_distortion_p1`, `camera_distortion_p2` | mm、px；瞄准点 `[x,0,z]` 在镜面内；主点 `(cx,cy)` 在有效像素范围内且需成对输入；畸变系数取自标定，`k1–k3` 径向、`p1–p2` 切向（x 右、y 下），默认均为 0 |
| 薄膜层数、各层厚度和折射率 | `film_layers` | 厚度 nm；每层提供 `n_real`/`n_imag`，或 `[波长nm,n,k]` 色散表 |
| 镜面基底材料的折射率 | `substrate_n_real`, `substrate_n_imag` 或 `substrate_dispersion` | 常数或 `[波长nm,n,k]` 色散表 |
| 相机 RGB 响应（可选） | `rgb_inputs` | 光源 SPD、物体反射率和相机 R/G/B 响应曲线，均按波长采样 |

如果目标是预测 RGB，还需要相机光谱响应数据；仅有相机型号时，也需取得其可用的响应曲线。薄膜与基底的 `n`、`k` 应来自测量或可靠材料数据，不能把当前示例值当作实物参数。


### 多层膜配置

在 `legacy/optical_model_input.json` 中，`film_layers` 按光线传播顺序从空气侧到镜面基底排列：

```json
"film_layers": [
  {"name": "high_index", "n_real": 2.1, "n_imag": 0.0, "thickness_nm": 80.0},
  {"name": "low_index", "n_real": 1.45, "n_imag": 0.0, "thickness_nm": 120.0}
]
```

镜面基底默认使用 `substrate_n_real` / `substrate_n_imag` 常数。若有基底或金属镜的色散数据，可配置 `substrate_dispersion`，格式同样为 `[[波长nm, n, k], ...]`；计算会逐波长插值并同时更新覆膜和裸镜光谱，例如：

```json
"substrate_dispersion": [[380, 0.25, 2.8], [550, 0.38, 3.8], [780, 0.55, 4.8]]
```

薄膜层的色散则配置在对应层的 `dispersion` 字段。两类数据里的 `n` 和 `k` 都需要来自材料测量或可靠数据源。

当前镜面下部的高反射膜是 10 层高分子四分之一波堆，从空气侧起为 5 对 **PEI / PDMS**。光学常数取自 Zhang 等，*Appl. Opt.* **59**, 2337–2344 (2020)，由 [refractiveindex.info](https://refractiveindex.info/) 以 CC0 收录：聚醚酰亚胺（PEI，550 nm 附近 n≈1.63）为高折射率层，聚二甲基硅氧烷（PDMS，10:1，n≈1.40）为低折射率层。厚度按 560 nm、相机入射角约 22.6° 的四分之一波条件设计，使这一高分子膜堆在设计波长附近高于裸金属镜。两种聚合物的折射率差不大，高反射带因此比较窄，不是整个可见光都高于裸镜。金属基底的 n、k 仍是占位值。
若材料折射率随波长变化，可用 `dispersion` 替代薄膜层的固定 `n_real`/`n_imag`：`[[380, 2.1, 0.0], [550, 2.0, 0.0], [780, 1.95, 0.0]]`，每行依次为波长（nm）、折射率实部 `n`、消光系数 `k`。旧版单层参数会在运行时自动迁移成一层 `film_layers`。

### 可选 RGB 积分输入

若要估算相机通道响应，在配置中增加 `rgb_inputs`。光源 SPD 与物体反射率使用 `[[波长nm, 值], ...]` 曲线；物体反射率需在 0–1 之间，SPD 可用任意非负相对单位。相机响应提供归一化到 0–1 的 R/G/B 三条曲线：

```json
"rgb_inputs": {
  "illuminant_spd": [[380, 0.2], [550, 1.0], [780, 0.1]],
  "object_reflectance": [[380, 0.5], [550, 0.7], [780, 0.4]],
  "camera_sensitivity": {
    "R": [[380, 0.0], [550, 0.2], [780, 0.9]],
    "G": [[380, 0.1], [550, 1.0], [780, 0.1]],
    "B": [[380, 0.9], [550, 0.2], [780, 0.0]]
  }
}
```

这些曲线只是格式示意，必须换成实际光源、物体与摄像头数据。输出为覆膜/裸镜各自共享最大值归一化的相对线性 RGB 通道响应，并按几何射线命中的镜面分区选择“实际观测”通道值；它不是经过白平衡、色彩校正和显示转换后的图像颜色。缺少 `rgb_inputs` 时报告与交互页面会明确显示 RGB 未计算。

注意：TMM 的整体反射率包含膜层与基底界面的相干反射/干涉。`transmittance_into_substrate_unpolarized` 是进入半无限吸收基底的功率，不是从基底背面再次返回摄像头的光；在当前模型中它等于末层基底吸收，且满足 `R + 薄膜吸收 + Tsub = 1`。模型将薄膜视为被动层，不计算独立荧光、热辐射或其他自发光；若“薄膜放射”指这些过程，需要提供发射光谱，或温度与发射率数据。当前也尚未加入物体表面 BRDF、镜面粗糙度、真实镜头/传感器响应与运动模糊。
