# 全身高清骨架

两位 Visible Human 样本共享 0.25 mm 体素格距。逐块重建了颅面以下的骨表：按 Z 分片读取实体占用，使用相邻切片进行滤波，在细格距上提取等值面，焊接片边并简化显示三角面。扫描数据的采集精度决定了可恢复的个体细节。

颅面沿用上一版的 22 块颅骨和 28 颗牙。手和足改为每侧 14 个指骨、14 个趾骨独立部件。分割最初按每根手指或脚趾给一个标签；本版按其弯曲中心线、长度与体积配准 BodyParts3D 的各节骨形。第一至第七肋的左右肋软骨按肋端和胸骨位置配准；椎间盘按相邻椎体配准。男性含 23 个椎间盘，女性由于样本有第六腰椎，含 24 个。T12 及女性 L6 的盘使用邻近节段的模板补形。颅面、指趾节、软骨和缺损肘区均含游戏建模估计。

male.glb、female.glb 是米制静态角色资产，Y 向上、+Z 朝前。每个部件为独立命名网格，牙齿和软骨各有材质。bones.json 记录图谱来源、区域及行程偏移。male-runs.gz、female-runs.gz 解压后每行四个小端 int16，分别为起始 X、长度、Y、Z。格心原图谱 LPS 坐标为 (索引 + 0.5) × 0.25 mm，减掉 originLpsMm 后按 [X, Z, -Y] 重排、除以 1000，得到 GLB 米制坐标。各部件独立采样，体素数为部件加总。

## 来源与改编

BodyParts3D，© The Database Center for Life Science。[数据与许可](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html)。

Alavi & Asseln (2026), Visible-Human-3d-Models，[数据](https://doi.org/10.57967/hf/10464)。Andreassen et al. (2023), Three Dimensional Lower Extremity Musculoskeletal Geometry of the Visible Human Female and Male，[论文](https://doi.org/10.1038/s41597-022-01905-2)。基于 NLM Visible Human Project。此模型与占用数据以 CC BY 4.0 提供。

build/ 附核心重建与配准脚本。输入为前两版的逐部件数据、BodyParts3D 体素表面及原生 Visible Human 分割。独立的 Sutures.html 对照原始 OBJ、当前角色头骨及分骨着色的原始 OBJ，三者使用相同配准和机位。
