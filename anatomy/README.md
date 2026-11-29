# 人体分层体素与运动实验

运行目录中的本地服务器，在浏览器中打开打印的地址。查看器仅依赖 Python 3.10 或更新版本的标准库及支持 WebGL 2 的浏览器，资源随仓库分发。

```sh
git lfs pull
python3 anatomy/serve.py --port 8786
```

主坐标采用原始图谱毫米坐标，Z 向头端，前方为 −Y，左侧为 +X。独立标签允许空间包含与相交。轴位横切读取真实占用格。左肘支持两帧实测角度及手动 75° 的重体素化截面，含 45 个组织标签，皮肤仅保存左臂范围。在连续表面模式可进行头颈、肘部、呼吸和心动检查。在“发丝微区”可看皮肤表面上单根发丝的局部试样。

- [组织来源、许可、模型假设和验证范围](sources.html)
- [逐部件清单与 FMA 概念](data/anatomy.json)
- [支持关系与血流方向](data/relations.json)
- [体素和运动质量检查](data/validation.json)
- [胸部跨图谱接触检查](data/thorax-validation.json)

全身肌骨的静态三维表面使用皮肤约束校正，直接打开 `/viewer/#body/full/all` 可检查全部组织。装配时在 2 mm 网格上填充皮肤轮廓，以平滑位移把浅表组织收回皮下。跨来源的腿部神经先依据足底轮廓校正高度，位移向膝部渐消。该校正用于外观装配；单件原面、标签体素和各运动预设各自使用原有数据。

在「全身肌骨」选择「面肌正面」或「面肌侧面」可查看表情肌和咀嚼肌。肌束可按中文名或 FMA 编号检索，选择单件后可查看 0.25 mm 实体横切。

## 文件格式

每个部件的 `scale` 表示每毫米的格数。体素中心为 `(index + 0.5) / scale` 毫米。volume 文件存放独立 zlib 数据段。清单中的 volume 为文件序号与部件起始偏移，slabs 为 8 mm 高度编号、部件内偏移、压缩字节数。每段解压后为小端 int16 四元组，依次表示 X 起点、连续格数、Y、Z，并按 Z、Y、X 排序。pose 文件沿用相同编码，偏移见 poses.json。发丝微区有独立局部原点和格距，见 hair.json；hair-micro.gz 存放按发丝构建的行程。

mesh 文件为 gzip 包，每个部件依次编码顶点位置、法线及三角形索引。位置为 uint16，除以 32 并加上包围盒下界后得到毫米。法线为 int8，除以 127。索引按顶点数选 uint16 或 uint32。主查看面使用来源表面及相同空间坐标；肺叶查看面从接触修正后的体素重建，发丝查看面从程序试样的体素重建。

## 从源数据重建

需 Python 3.10+、NumPy、SciPy、scikit-image、Pillow、fast-simplification、C++17 编译器及 Node.js。查看器随附编译产物。JavaScript 源码使用 three 0.160.0 兼容接口及 esbuild。先在 anatomy 目录安装本地构建依赖，然后从仓库根目录运行。

```sh
npm install --prefix anatomy --no-save --package-lock=false three@0.160.0 esbuild
python3 anatomy/build/inputs.py /tmp/anatomy-inputs
python3 anatomy/build/bake.py /tmp/anatomy-inputs /tmp/anatomy-work
node anatomy/build/decode-glb.mjs /tmp/anatomy-inputs/za
python3 anatomy/build/supplement.py /tmp/anatomy-inputs /tmp/anatomy-work
python3 anatomy/build/contact.py /tmp/anatomy-work
python3 anatomy/build/solid-display.py /tmp/anatomy-work
python3 anatomy/build/pack.py /tmp/anatomy-work anatomy/sources/partof.tsv anatomy/data
python3 anatomy/build/fit-body-surface.py
python3 anatomy/build/rig.py /tmp/anatomy-inputs/isa.zip
python3 anatomy/build/posed.py /tmp/anatomy-work
python3 anatomy/build/circulation.py
python3 anatomy/build/hair.py /tmp/anatomy-inputs/isa.zip
python3 anatomy/build/portrait-skin.py /tmp/anatomy-inputs/portrait
python3 anatomy/build/groom.py
python3 anatomy/build/portrait-groom.py
python3 anatomy/build/outer-surface.py
python3 anatomy/build/body_surface.py
python3 anatomy/build/relations.py
python3 anatomy/build/thorax.py
python3 anatomy/build/facial-muscles.py /tmp/anatomy-inputs/face
python3 anatomy/build/verify.py
anatomy/node_modules/.bin/esbuild anatomy/viewer/app.js --bundle --minify --outfile=anatomy/viewer/app.min.js
```

使用空的重建目录会重做全部部件。复用相同输入和目录时，可从上次完成的部件继续。原始动捕文件存放在 sources；几何输入清单带 SHA-256。Z-Anatomy 神经组继承 CC BY-SA 4.0，4.3 OBJ 衍生部件遵循发布方所列 CC BY-SA 2.1 JP，DBCLS 4.0 数据遵循 CC BY 4.0。图谱源和逐组划分见来源页。

可选的界面回归检查使用 Playwright 和本机 Chrome。启动查看器后运行 `node anatomy/build/check-viewer.cjs`；该脚本会重新生成 previews 下的实机截图。

### 角色头部造型参考

这一版采用偏分后梳短发。鼻梁、鼻翼、眼睑折痕、眉形和主要发束同步烘入头部 0.25 mm 实体格。外皮近景另用细丝、眼睑湿缘和角膜反光表现格距以下的细节。可以在 [同机位实机对照](previews/portrait-reference-study.jpg) 中比较改动前后的正面、侧面和后脑。

造型参考包括 [MetaHuman《Blue Dot》男性数字替身](https://www.metahuman.com/spotlights/behind-the-scenes-on-blue-dot-metahuman-animator-brings-stunning-fidelity-to-cinematics)、[Unity《The Heretic》Gawain 制作分解](https://unity.com/blog/technology/making-of-the-heretic-digital-human-character-gawain) 与 [Epic Digital Humans 的眼角和毛发近景](https://dev.epicgames.com/documentation/en-us/unreal-engine/digital-humans?application_version=4.27)。头部形变与发型沿用当前图谱角色坐标。

### 附着区近看

在全身查看器中选择「附着与联动近看」，可切换左肘和二尖瓣。左肘使用相互独立的屈伸与旋前参数，二尖瓣读取同一循环模型的左房、左室压力。三维视图驱动几何表面，小窗以 0.125 mm 间距对当前姿态作实体横切。两套近看模型与全身查看器共用图谱坐标。

重建时将下方的 `WORK` 替换为已有部件的烘焙目录，`STLS` 替换为用于缓存五个 BodyParts3D 3.0 STL 的目录。构建脚本会校验源文件的 SHA-256。

```sh
python3 anatomy/build/attachments.py WORK STLS
anatomy/node_modules/.bin/esbuild anatomy/viewer/attachments.js --bundle --minify --outfile=anatomy/viewer/attachments.min.js
anatomy/node_modules/.bin/esbuild anatomy/build/check-attachments.mjs --bundle --platform=node --outfile=/tmp/check-attachments.cjs
node /tmp/check-attachments.cjs anatomy/data
```

左肘验证覆盖 25 组姿态，检查肌腱两端接缝、尺骨对旋前参数的独立性及桡骨远端移动方向。心脏验证覆盖 200 个周期采样，测量腱索绑定顶点与乳头肌表面的距离。体素切片另用 1 mm 校准立方体检查占用格数。

### 转头与心动的接触检查

全身查看器支持 `/#neck` 和 `/#heart`。可以切换正、侧、背面；心壁支持实体和透视两种显示。头颈转动、心脏和血管分别在共享的四面体控制格内变形。跨越控制格面的原始三角形先沿格面及对角面切分，光照法线使用相邻格点平均切线。心腔容积按原图谱的相对容积拟合，瓣口驱动为近似。原始体素横切为静止参考，动态接触检查针对三维表面。

下面的命令在部件烘焙和附着区数据生成后运行。

```sh
python3 anatomy/build/fit-superficial.py WORK
anatomy/node_modules/.bin/esbuild anatomy/build/fit-coupling.mjs --bundle --platform=node --outfile=/tmp/fit-coupling.cjs
node /tmp/fit-coupling.cjs anatomy/data
anatomy/node_modules/.bin/esbuild anatomy/build/check-coupling.mjs --bundle --platform=node --outfile=/tmp/check-coupling.cjs
node /tmp/check-coupling.cjs anatomy/data
```


### 全身高清特写

「高清部件特写」可按器官系统选择结构。全身及联动视图将配准来源的法线投到原图谱表面，保持接触轮廓。单件特写显示配准后的高密度网格。点击「高清细节」可保持相机位置切回图谱基准面。535 个配准部件的网格合计 8,171,738 面，原有对应表面为 1,266,670 面。高清来源和原图谱之间的双向采样距离 P95 可在部件信息中查看。

107 块骨支持分别查看两个 Visible Human 标本。特写仅将标本平移到画面中心，保留各自的毫米尺寸。「局部体素」和「体素横切」读取所选标本归档的 0.25 mm 实心格。采集间距另列于界面。0.125 mm 高清图谱特写按所选表面采样。若源网格存在边缘异常，切片会标明使用图谱原始实心格。全身静止横切继续使用各标签已保存的占用。

从仓库根目录运行以下命令可重建并核对高清数据。STL 清单固定到仓库版本并逐文件校验 Git blob。标本来自本项目早期的男女全身骨架归档。构建依赖见上文。

```sh
python3 anatomy/build/detail.py /tmp/anatomy-work /tmp/anatomy-stl /tmp/anatomy-hd-cache
python3 anatomy/build/specimens.py
python3 anatomy/build/audit-detail.py
```

- [高清资源逐件校验](data/detail-audit.json)
- [男女标本骨骼的来源与原始间距](../paired-skeletons-full-hd/README.md)
- [实机近看对照](previews/hd-audit.jpg)


### 全身外形近看

外皮模式提供躯干正面、肩背、肘与前臂、手背、膝部、小腿后侧和足背机位。锁骨、肩胛、肌腹、髌骨、跟腱以及手足腱脊的起伏同时用于外皮表面与 0.5 mm 身体实体格。近景的二十片甲面按末节骨方向投射到细化后的皮肤，四肢与胸前的体毛随皮肤曲面分布。这两类细节使用独立表面几何。模型表现的是图谱人物的静止外形。

- [全身与局部实机近看](previews/body-portrait.jpg)
- [同机位无纹理体素对照](previews/body-solid-comparison.jpg)

### 肌骨、外皮与发丝近看

「全身肌骨」可直接定位肩胸、前臂或膝周。肌肉表面按各部件的长轴和分段中心生成随肌腹转向的束纹，用于辨读走向。束纹和皮肤毛孔均为程序材质。关闭「高清细节」可在原相机位置查看图谱基准面。

「外皮毛发」提供面部、侧脸、后脑、鼻唇、眉发际与手背近看。高清外观将 Lee Perry-Smith 的头部扫描肤色和皮纹配准到当前图谱，重新塑造鼻唇深度与睑缘，按原眼裂布置 248 根睫毛。全身皮肤叠加取自额部的微纹。底层发团覆盖 3,999 束三维发束，近景沿发束实例化 95,976 根细丝，另含 21,000 根底层发丝、22,497 根散发与 2,360 根眉毛。皮肤和毛发的来源、归属及改作说明见 [来源页](sources.html)。高清着色用于静态外观，原始标签横切保留图谱数据。「全身体素原形」的无纹理头部读取细化后的 0.25 mm 占用格。

「发丝微区」从 121 个图谱皮肤锚点生成独立发丝。每格 8 µm，直径按根部半径和末端渐细系数生成。表面由实心格横截面提取，原始占用在 hair-micro.gz 中。整束、发根、单根三个镜头共用同一份几何。单根视图隔离一个连续索引段，比例尺按相机目标平面的毫米尺寸显示。场景按设备像素比绘制，最高 3 倍和 1000 万像素。


### 全身体素原形

在「全身体素原形」里可选择全身、正面、侧面、背面、鼻唇、耳廓、后脑发束和手部。拖动旋转或播放环绕。原始占用对照在同一机位、格距和灯光下切换全身数据。皮肤、眼、耳和毛发使用同一灰模材质。显示器直接沿视线遍历占用格，命中首个非空格后写入该格的深度。普通光照使用占用梯度；「突出格面」把光照方向切向命中的立方体面。局部取样窗和轴位横切都读取同一份原始砖数据。

静止外形共有两个区域，颈部以下 0.5 mm，头部 0.25 mm。身体从图谱外皮与体毛标签采样，再用同一组三维位移细化躯干、四肢和手足。原始身体占用和法线独立保留供同机位比较。头部以同一套图谱为基准，鼻唇和外耳进行限于局部的体积塑形，上下睑缘沿皮肤开口生成，后脑与侧头发束沿发团引导线填入体素。造型参数为游戏模型设定。占用数量仅计算外部组织标签。静止实体原形与运动预设使用各自的数据，内部组织和联动仍在图谱预设中查看。

8³ 砖索引按 Z、Y、X 排列。0 为空，1–6 表示均一组织，16 起索引混合砖。每个混合砖按 X 最快顺序存 512 个四位标签。法线包由这些占用格滤波求梯度生成。重建流程如下。

```sh
python3 anatomy/build/exterior-voxels.py body
python3 anatomy/build/exterior-voxels.py head
python3 anatomy/build/exterior-normals.py body
python3 anatomy/build/exterior-normals.py body-reference
python3 anatomy/build/exterior-normals.py head
python3 anatomy/build/exterior-normals.py reference
python3 anatomy/build/check-exterior.py
```

- [逐格差异和侧面轮廓校验](data/exterior-validation.json)
- [无纹理实机环绕](previews/voxel-exterior-orbit.mp4)
- [同机位灰模对照](previews/voxel-exterior-views.jpg)

## 下一阶段：分层复刻写实角色

以人体实验提交 `3408a05` 为基线。首个复刻对象选用 Blender Studio 开放电影《Charge》的写实角色 Einar v1。官方提供带动画绑定的角色源文件，采用 CC-BY 授权。资产署名为 “Einar Rig (CC-BY) Blender Foundation | studio.blender.org”。[官方模型与授权](https://studio.blender.org/characters/einar/v1/)

| 层级 | 复刻时保留的内容 | 检查方式 |
| --- | --- | --- |
| 骨骼 | 将人体实验中的实体骨骼配准到角色比例，保存骨块编号及其与动画关节的对应关系。机械左臂的刚性部件单独编号。 | 隐藏皮肤和服饰，在抬臂、屈肘时检查关节中心与骨块位置。 |
| 皮肤 | 可见部位以角色源网格为准。制作团队说明衣下不可见的身体曾在重拓扑时移除，导入时先查明缺面范围，用已有人体外皮配准补全，并记录补全区域。 | 脱掉外衣，从前、侧、后及截面检查皮肤是否连续。[官方重拓扑说明](https://studio.blender.org/training/realistic-human-research/retopology/) |
| 外部服饰 | 每件衣物保留独立体素占用、部件编号及绑定关系。记录袖口、衣领等处与皮肤之间的间隙。 | 单件开关服饰，用同机位近景对照源模型，检查轮廓、厚度与层间间隙。 |

碰撞判定作为复刻后的独立实验。碰撞体引用同一组部件编号，允许单独设定分辨率、接触间隙和碰撞配对。先测转头时的下颌与衣领、屈肘时的手臂与衣袖，再测机械臂与躯干。用相同动作、姿态和帧率对比常规蒙皮网格配碰撞体与分层体素配碰撞体，记录最大穿透深度、持续穿透帧数、碰撞耗时和内存。由结果判断体素在哪些部位能改善穿模，以及为此付出的运行成本。

Einar 分层原型已完成首轮测试，包含原作三维表面、配准骨架、衣下补建皮肤、独立服饰和两档碰撞格距。[实验、查看器与测量结果](einar/README.md)
