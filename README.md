# 体素建模实验

[人体分层与运动实验](anatomy/README.md)收录了组织体素、真人动作驱动、心动循环和可运行的查看器。

首个快照保存 0.25 mm 男女全身骨架、局部骨形对照及三块独立标本的体素化试样。

| 内容 | 文件 |
| --- | --- |
| 男女全身、局部近景与体素横切 | [全身查看器](paired-skeletons-full-hd/Skeletons.html) · [预览](paired-skeletons-full-hd/Full.jpg) |
| 可导入的男女 GLB、实心体素行程和逐骨索引 | [模型包](paired-skeletons-full-hd/Skeletons-025mm.zip) · [格式与来源](paired-skeletons-full-hd/README.md) |
| 颅缝对照与原始身体分割 | [颅缝对照](paired-skeletons-full-hd/Sutures.html) · [分割查看器](paired-skeletons/Scan.html) |
| 肩胛骨、股骨、腕舟骨的角色、图谱和独立标本对照 | [对照查看器](body-atlas-review/Review.html) · [采样测量](body-atlas-review/audit.json) |
| 三块独立标本的体素数据与表面 | [试样包](body-atlas-review/VoxelSamples.zip) · [来源与各自许可](body-atlas-review/SOURCES.txt) |

## 在本地查看

安装 Git LFS 后运行以下命令。下载完成后，在浏览器中打开上表对应的本地 HTML。

```sh
git lfs install
git clone https://github.com/BlacksoilShi/voxel-modeling-lab.git
cd voxel-modeling-lab
git lfs pull
```

全身骨架沿用 Visible Human 与 BodyParts3D 等来源。独立标本试样用于参照：肩胛骨和股骨采用 CC BY-NC 4.0，腕舟骨采用 CC BY-SA 4.0。不同个体经过配准再展示；格距描述体素大小，解剖细节取决于各自的输入数据。
