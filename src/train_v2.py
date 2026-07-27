import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import roc_auc_score, accuracy_score
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


def main():
    # ==================== 解析命令行参数 ====================
    parser = argparse.ArgumentParser(description='乳腺癌分类训练 V2')
    parser.add_argument('--data_dir', type=str, default='../data', help='数据目录，包含 train/val 子文件夹')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=96, help='批次大小')
    parser.add_argument('--lr', type=float, default=5e-5, help='初始学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='权重衰减')
    parser.add_argument('--num_workers', type=int, default=2, help='数据加载线程数')
    parser.add_argument('--save_dir', type=str, default='./checkpoints_v2', help='模型保存目录')
    parser.add_argument('--patience', type=int, default=15, help='早停耐心值（验证Loss不降则停止）')
    args = parser.parse_args()

    # ==================== 设备配置 ====================
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    if torch.cuda.is_available():
        print(f'显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')

    # ==================== 数据增强（训练集更强）====================
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((512, 256)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((512, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # ==================== 加载数据集 ====================
    image_datasets = {
        'train': datasets.ImageFolder(os.path.join(args.data_dir, 'train'), data_transforms['train']),
        'val': datasets.ImageFolder(os.path.join(args.data_dir, 'val'), data_transforms['val'])
    }
    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=True, persistent_workers=True),
        'val': DataLoader(image_datasets['val'], batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=True, persistent_workers=True)
    }
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    print(f'类别: {class_names} | 训练: {dataset_sizes["train"]} | 验证: {dataset_sizes["val"]}')

    # ==================== 模型（含 Dropout）====================
    model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 2)
    )
    model = model.to(device)

    # ==================== 损失函数、优化器、调度器 ====================
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler()

    os.makedirs(args.save_dir, exist_ok=True)
    best_acc = 0.0
    best_loss = float('inf')
    patience_counter = 0

    print('\n' + '='*70)
    print(f'🔥 训练启动 | 轮数: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}')
    print('='*70)

    # ==================== 训练循环 ====================
    for epoch in range(args.epochs):
        # ---------- 训练阶段 ----------
        model.train()
        train_loss = 0.0
        train_labels, train_preds, train_probs = [], [], []
        pbar = tqdm(dataloaders['train'], desc=f'Epoch {epoch+1}/{args.epochs} [训练]')
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast():
             outputs = model(inputs)
            loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            train_labels.extend(labels.cpu().numpy())
            train_preds.extend(preds.cpu().numpy())
            train_probs.extend(probs.detach().cpu().numpy())
            pbar.set_postfix({'Loss': f'{loss.item():.4f}'})

        train_loss /= dataset_sizes['train']
        train_acc = accuracy_score(train_labels, train_preds)
        train_auc = roc_auc_score(train_labels, train_probs)

        # ---------- 验证阶段 ----------
        model.eval()
        val_loss = 0.0
        val_labels, val_preds, val_probs = [], [], []
        with torch.no_grad():
            for inputs, labels in tqdm(dataloaders['val'], desc=f'Epoch {epoch+1}/{args.epochs} [验证]'):
                inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                with autocast():
                 outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                probs = torch.softmax(outputs, dim=1)[:, 1]
                val_labels.extend(labels.cpu().numpy())
                val_preds.extend(preds.cpu().numpy())
                val_probs.extend(probs.detach().cpu().numpy())

        val_loss /= dataset_sizes['val']
        val_acc = accuracy_score(val_labels, val_preds)
        val_auc = roc_auc_score(val_labels, val_probs)
        scheduler.step()

        print(f'Epoch {epoch+1}/{args.epochs} | '
              f'Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} AUC: {train_auc:.4f} | '
              f'Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} AUC: {val_auc:.4f} | '
              f'LR: {optimizer.param_groups[0]["lr"]:.2e}')

        # ---------- 保存最佳模型 ----------
        if val_acc > best_acc:
            best_acc = val_acc
            best_loss = val_loss
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'best_model.pth'))
            print(f'  ⭐ 新最佳 (Acc: {best_acc:.4f})')
            patience_counter = 0
        else:
            patience_counter += 1

        # ---------- 早停 ----------
        if patience_counter >= args.patience:
            print(f'⏹️ 早停触发，验证 Loss 连续 {args.patience} 轮未改善，停止训练')
            break

    print(f'\n✅ 训练完成！最佳 Val Acc: {best_acc:.4f}, 对应 Val Loss: {best_loss:.4f}')
    print(f'💾 模型保存在: {args.save_dir}/best_model.pth')


if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    main()