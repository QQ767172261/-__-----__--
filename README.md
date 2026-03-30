智慧光伏巡检-**清洁污染 太阳能电池板 光伏巡检太阳能电池板航拍缺陷数据集**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/233a3844778440a0b0545bcc062ab855.png)

目标检测
3276张 4类
names: ['bird_drop', 'cracked', 'dusty', 'panel']
名称： ['鸟粪', '破裂', '积尘', '电池板']
3276张 按8:1:1比例划分
train：2620张，val：328张，test：328张
标注文件为YOLO适用的txt格式。
可以直接用于yolo模型训练。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3b8ca1b847f644adade2ecc581622b2d.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6c806d2f8473490aa4759a6ef1c6395c.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/60c4c366449f4064bc8465691833805f.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1391a9ae1f5e43b785bb335e8521b11d.png)


### ☀️ 光伏太阳能电池板缺陷检测数据集

本数据集专为无人机光伏巡检场景设计，数据集中涵盖了电池板本体及其三种主要缺陷类型（鸟粪、破裂、积尘），旨在支持高精度目标检测算法的训练，助力光伏电站的自动化运维。

#### 数据集概览

| 属性维度 | 详细描述 |
| :--- | :--- |
| **数据集名称** | 清洁污染太阳能电池板光伏巡检缺陷数据集 |
| **图像总数** | **3,276** 张 |
| **采集视角** | 无人机航拍（可见光/红外融合） |
| **标注格式** | YOLO 格式 (`.txt` 归一化坐标) |
| **数据划分** | 训练集 : 验证集 : 测试集 = **8 : 1 : 1** |
| **检测任务** | 目标检测 (Object Detection) |
| **适用模型** | YOLOv8, YOLOv9, YOLOv10, YOLOv11 等 |

#### 类别定义与标签映射

数据集中包含 4 个类别，涵盖了正常电池板背景与三种典型的污染/缺陷情况：

| 类别 ID | 标签名称 (Label) | 中文名称 | 缺陷/特征描述 |
| :---: | :--- | :--- | :--- |
| 0 | `bird_drop` | **鸟粪** | 鸟类排泄物遮挡，通常呈点状或条状，会造成局部热斑效应。 |
| 1 | `cracked` | **破裂** | 电池板表面物理裂纹或破碎，严重影响发电效率及安全性。 |
| 2 | `dusty` | **积尘** | 表面覆盖灰尘或污垢，通常呈片状分布，导致透光率下降。 |
| 3 | `panel` | **电池板** | 正常的太阳能电池板区域，作为背景参照或用于计数统计。 |

#### 数据集划分统计

| 子集名称 | 图像数量 | 占比 | 用途 |
| :--- | :--- | :--- | :--- |
| **训练集** | 2,620 | 80% | 用于模型学习光伏板的纹理特征及缺陷模式 |
| **验证集** | 328 | 10% | 用于调整超参数，监控训练过程中的过拟合情况 |
| **测试集** | 328 | 10% | 用于最终评估模型在未见过的航拍图像上的泛化能力 |
| **总计** | **3,276** | **100%** | - |

---

### 🛠️ YOLOv8 训练代码与流程

以下代码基于 `ultralytics` 库，提供了从配置文件到训练脚本的完整实现。

#### 1. 准备工作：创建 `data.yaml`

请在项目根目录下创建 `data.yaml` 文件，内容如下。请确保目录结构与文件路径对应。

```yaml
# data.yaml
# 数据集根目录路径 (根据实际解压路径修改)
path: ./solar_panel_dataset 

# 训练集、验证集、测试集图片路径
train: images/train
val: images/val
test: images/test

# 类别数量
nc: 4

# 类别名称 (顺序必须与数据集标注一致)
names:
  0: bird_drop   # 鸟粪
  1: cracked     # 破裂
  2: dusty       # 积尘
  3: panel       # 电池板
```

#### 2. Python 训练脚本 (`train.py`)

你可以直接运行以下 Python 代码来启动训练。代码包含了环境检查、模型加载和训练参数配置。

```python
from ultralytics import YOLO
import torch
import os

def train_solar_panel_model():
    # 1. 检查 CUDA 是否可用
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"当前使用设备: {device}")

    # 2. 加载预训练模型
    # 推荐使用 yolov8n.pt (nano) 进行快速推理，或 yolov8m.pt (medium) 追求更高精度
    # 确保当前目录下有预训练权重文件，或者 Ultralytics 会自动下载
    model = YOLO('yolov8n.pt')  

    # 3. 开始训练
    # data: 指定上面创建的 yaml 文件路径
    # epochs: 训练轮数，光伏缺陷通常特征明显，100-300轮即可收敛
    # imgsz: 图像尺寸，航拍图通常较大，建议保持 640 或更高
    results = model.train(
        data='data.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        device=device,
        workers=4,          # 数据加载线程数
        name='solar_defect_v8', # 训练任务名称
        project='runs/detect',  # 结果保存目录
        optimizer='SGD',    # 优化器，也可选 'AdamW'
        patience=50,        # 早停机制，50轮无提升则停止
        save=True,          # 保存检查点
        plots=True          # 生成训练曲线图
    )

    print("训练完成！模型保存在 runs/detect/solar_defect_v8/weights/best.pt")

if __name__ == '__main__':
    # 确保已安装 ultralytics: pip install ultralytics
    train_solar_panel_model()
```

#### 3. 命令行训练方式 (替代方案)

如果你习惯使用命令行，也可以直接运行以下命令：

```bash
# 使用 YOLOv8n 模型训练 100 轮
yolo detect train data=data.yaml model=yolov8n.pt epochs=100 imgsz=640 batch=16 device=0
```

#### 4. 推理与验证

训练完成后，你可以使用以下代码对测试集或新图片进行验证：

```python
from ultralytics import YOLO

# 加载训练好的最佳模型
model = YOLO('runs/detect/solar_defect_v8/weights/best.pt')

# 预测单张图片
results = model('path/to/test_image.jpg')

# 显示结果
results[0].show()

# 验证模型在测试集上的表现 (mAP)
metrics = model.val()
print(f"mAP50: {metrics.box.map50}")
```

### 💡 训练建议

1.  **数据增强**：光伏板在航拍图中可能呈现不同的角度，YOLOv8 默认开启 Mosaic 和 MixUp 增强，这对提高模型对不同光照和角度的鲁棒性非常有帮助。
2.  **小目标检测**：鸟粪和裂纹可能属于小目标。如果发现漏检，可以尝试在 `train` 参数中增加 `close_mosaic=10`（最后10轮关闭马赛克增强）以提高定位精度。
3.  **预训练权重**：确保联网或本地有 `yolov8n.pt` 权重文件，迁移学习能显著加快收敛速度。
