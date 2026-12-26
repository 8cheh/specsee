# SpecSee(光谱视觉照妖镜)

桌面光谱仿真：竖直铝镜前面放一块离开镜面、并且可以倾斜的高分子板。相机在镜子正前方，能同时看到方块本身、裸镜反射，以及薄膜反射。薄膜转到挡住镜面光路时，裸镜这一路变成先透过薄膜、再被镜子反射、再透回来。

坐标单位是毫米。桌面 `z = 0`，镜面 `y = 0`，宽度沿 `x`，高度沿 `z`。相机和方块都在 `y > 0`。默认相机在 `(0, 600, 450)`，方块约 `20 × 20 × 20`。

## 仓库结构

```
src/specsee/     交互仿真、光谱追踪、像移正演与反演
docs/            物体平移与像变的推导
data/            薄膜实测光谱
tests/           回归检查
legacy/          早期覆膜薄层模型和 Optiland 场景
```

## 运行

交互平台仅依赖 `numpy` 和 `numba`：

```powershell
python -m pip install -r requirements.txt
python src/specsee/server.py
```

如需运行 `legacy/` 下的早期覆膜模型或 Optiland 脚本，请安装可选依赖 `legacy`：

```powershell
python -m pip install -e ".[legacy]"
```

浏览器打开 http://127.0.0.1:8891 。拖动滑条先出预览，松开后按完整光谱重算。点相机画面可以看该像素的分路光谱。默认使用**固定相机**模式，与像移推导一致；如需旧版“始终瞄准当前方块裸镜虚像”的观察视角，可在侧栏切换相机模式。页面下方内置了固定相机下的**像移正演与反演**面板。

物体从 `(a, b)` 移到 `(c, d)` 时，像怎么变、以及怎样由合法的像反推物体运动，见 `docs/image_motion.pdf`。该推导与反演面向**点物体（方块中心）**和**薄膜正面反射**；像素采用连续坐标 `(u, v) ∈ [0, W] × [0, H]`，第 `(i, j)` 号光栅像素中心位于 `(i + 0.5, j + 0.5)`。命令行入口：

```powershell
$env:PYTHONPATH = "src"
python -m specsee.kinematics --from 0 180 --to 30 150 --invert
```

这里 `(a, b)` 是物体中心的 `(x, y)`，高度保持默认值。相机在这次计算中固定。

## 物理内核

- 相机光线在薄膜的前后表面和四个侧面上按菲涅耳公式分成反射和透射，镜子保持镜面反射。
- PMMA 折射率用 Sultanova、Kasarova、Nikolov，Acta Phys. Pol. A 116, 585 (2009) 的 Sellmeier 拟合，折射率随波长变化。
- 铝镜用 Rakić, Appl. Opt. 34, 4755 (1995) 的 `n, k`，反射率随波长和入射角变化。
- 照明用 CIE D65。方块和桌面按朗伯面着色，并追踪到灯的阴影光线；阴影穿过薄膜时计入菲涅耳透过和体内吸收。
- 颜色由 CIE 1931 2° 配色函数积分到 XYZ，再转到线性 sRGB 并做 sRGB 编码。
- 高分子板可选弱吸收 PMMA、实测样品 B3，或无吸收透明板。B3 光谱来自 [Specdata_bache](https://github.com/8cheh/Specdata_bache)；其原始透过率存在超出 `[0%, 100%]` 的紫外异常点（读取时会报告点数、最大值并截断至 `[0%, 100%]`），较稳妥使用区间为 `400–580 nm`，超出该区间渲染时界面与接口都会给出可信范围提示。

实时画面用确定性分光。薄膜单面反射大约 4%，随机采样在这个亮度上噪声太大。

## 检查

仅安装交互平台依赖时可运行核心检查：

```powershell
python -m unittest tests/test_kinematics.py tests/test_sim_platform.py -v
```

安装 `legacy` 依赖后可运行全部回归检查：

```powershell
python -m unittest discover -s tests -v
```

编译推导（`docs/image_motion.tex` 使用 `ctexart` 默认跨平台字体集：Windows 自动选用 `windows`、macOS 自动选用 `mac`、Linux 自动选用 `fandol`）：

```powershell
xelatex -output-directory=docs docs/image_motion.tex
```

在 Linux 上需安装 `texlive-xetex` 与 `texlive-lang-chinese`（含 Fandol 中文字体）；若需手动指定字体集（如 `fandol`、`mac`、`ubuntu`、`windows`），可通过命令行覆盖，例如：

```bash
xelatex -output-directory=docs -jobname=image_motion "\PassOptionsToClass{fontset=fandol}{ctexart}\input{docs/image_motion.tex}"
```
