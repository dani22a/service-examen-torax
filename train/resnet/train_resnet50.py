"""
Entrenamiento de clasificación de cáncer de pecho con ResNet50
Dataset: Chest CT-Scan Images (adenocarcinoma, large.cell.carcinoma, normal, squamous.cell.carcinoma)
"""

import os
import json
import time
import glob
import argparse
import warnings

from PIL import Image, ImageFile
import timm
import torch
import torchvision
from torchvision import datasets, transforms
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix as cm

warnings.filterwarnings("ignore")
ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_args():
    parser = argparse.ArgumentParser(description='Entrenar ResNet50 para clasificación de cáncer de pecho')
    parser.add_argument('--dataset', type=str, default='./Data',
                        help='Ruta al directorio del dataset (contiene train, valid, test)')
    parser.add_argument('--model-path', type=str, default='./',
                        help='Ruta donde guardar los modelos entrenados')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight-decay', type=float, default=0.0001)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--no-cuda', action='store_true', help='Desactivar CUDA')
    return parser.parse_args()


def cma(conf_matrix):
    """Análisis de matriz de confusión: recall, precision, F1"""
    recall = []
    precision = []
    f1 = []
    for i in range(conf_matrix.shape[0]):
        col_sum = conf_matrix.sum(axis=0)[i]
        row_sum = conf_matrix.sum(axis=1)[i]
        if col_sum > 0:
            recall.append(conf_matrix[i][i] / col_sum)
        if row_sum > 0:
            precision.append(conf_matrix[i][i] / row_sum)
        if col_sum > 0 and row_sum > 0:
            r = conf_matrix[i][i] / col_sum
            p = conf_matrix[i][i] / row_sum
            f1.append(2 * (r * p) / (r + p) if (r + p) > 0 else 0)

    recall = [x for x in recall if not np.isnan(x)]
    precision = [x for x in precision if not np.isnan(x)]
    f1 = [x for x in f1 if not np.isnan(x)]

    return [
        sum(recall) / len(recall) if recall else 0,
        sum(precision) / len(precision) if precision else 0,
        sum(f1) / len(f1) if f1 else 0
    ]


def train(n_epochs, loader, model, optimizer, criterion, use_cuda, save_path, model_name):
    train_accuracy_list = []
    train_loss_list = []
    train_recall_list = []
    train_precision_list = []
    train_f1_list = []

    valid_accuracy_list = []
    valid_loss_list = []
    valid_recall_list = []
    valid_precision_list = []
    valid_f1_list = []

    valid_acc_max = 0.0
    valid_r_max = 0.0
    valid_p_max = 0.0
    valid_f1_max = 0.0

    device = torch.device('cuda' if use_cuda else 'cpu')

    for epoch in range(1, n_epochs + 1):
        train_Confusion_matrix = np.zeros((4, 4))
        valid_Confusion_matrix = np.zeros((4, 4))

        train_loss = 0.0
        valid_loss = 0.0
        train_acc = 0.0
        valid_acc = 0.0

        model.train()
        start = time.time()
        for batch_idx, (data, target) in enumerate(loader['train']):
            target_1 = target
            data, target_2 = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            _, preds = torch.max(output, 1)
            loss = criterion(output, target_2)
            loss.backward()
            optimizer.step()
            train_Confusion_matrix += cm(
                preds.cpu().detach().numpy(), target_1.numpy(), labels=[i for i in range(4)]
            )
            train_acc = train_acc + torch.sum(preds == target_2.data)
            train_loss = train_loss + ((1 / (batch_idx + 1)) * (loss.data - train_loss))

        model.eval()
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(loader['valid']):
                target_1 = target
                data, target_2 = data.to(device), target.to(device)
                output = model(data)
                _, preds = torch.max(output, 1)
                loss = criterion(output, target_2)
                valid_Confusion_matrix += cm(
                    preds.cpu().detach().numpy(), target_1.numpy(), labels=[i for i in range(4)]
                )
                valid_acc = valid_acc + torch.sum(preds == target_2.data)
                valid_loss = valid_loss + ((1 / (batch_idx + 1)) * (loss.data - valid_loss))

        train_loss = train_loss / len(loader['train'].dataset)
        valid_loss = valid_loss / len(loader['valid'].dataset)
        train_acc = train_acc / len(loader['train'].dataset)
        valid_acc = valid_acc / len(loader['valid'].dataset)

        train_result = cma(train_Confusion_matrix)
        valid_result = cma(valid_Confusion_matrix)

        train_recall_list.append(train_result[0])
        train_precision_list.append(train_result[1])
        train_f1_list.append(train_result[2])
        valid_recall_list.append(valid_result[0])
        valid_precision_list.append(valid_result[1])
        valid_f1_list.append(valid_result[2])
        train_loss_list.append(train_loss)
        valid_loss_list.append(valid_loss)
        train_accuracy_list.append(train_acc)
        valid_accuracy_list.append(valid_acc)

        epoch_time = time.time() - start
        print(
            f'Epoch: {epoch}\n'
            f' Epoch Time: {epoch_time:.6f}\n'
            f'Training Acc: {train_acc:.6f}\n'
            f'Training Loss: {train_loss:.6f}\n'
            f'Training recall: {train_result[0]:.6f}\n'
            f'Training precision: {train_result[1]:.6f}\n'
            f'Training F1 Score: {train_result[2]:.6f}\n\n'
            f'Validation Acc: {valid_acc:.6f}\n'
            f'Validation Loss: {valid_loss:.6f}\n'
            f'Validation recall: {valid_result[0]:.6f}\n'
            f'Validation precision: {valid_result[1]:.6f}\n'
            f'Validation F1 Score: {valid_result[2]:.6f}'
        )

        if valid_acc >= valid_acc_max:
            print(f'\nValidation accuracy increased ({valid_acc_max:.6f} --> {valid_acc:.6f}). Saving model ...')
            torch.save(model.state_dict(), os.path.join(save_path, f'model_{model_name}_acc_max.pt'))
            valid_acc_max = valid_acc

        if valid_result[0] >= valid_r_max:
            print(f'\nValidation recall increased ({valid_r_max:.6f} --> {valid_result[0]:.6f}). Saving model ...')
            torch.save(model.state_dict(), os.path.join(save_path, f'model_{model_name}_r_max.pt'))
            valid_r_max = valid_result[0]

        if valid_result[1] >= valid_p_max:
            print(f'\nValidation precision increased ({valid_p_max:.6f} --> {valid_result[1]:.6f}). Saving model ...')
            torch.save(model.state_dict(), os.path.join(save_path, f'model_{model_name}_p_max.pt'))
            valid_p_max = valid_result[1]

        if valid_result[2] >= valid_f1_max:
            print(f'\nValidation F1 increased ({valid_f1_max:.6f} --> {valid_result[2]:.6f}). Saving model ...')
            torch.save(model.state_dict(), os.path.join(save_path, f'model_{model_name}_f1_max.pt'))
            valid_f1_max = valid_result[2]

        print('\n-------------------------------------------------------\n')

    train_loss_list = [i.cpu().tolist() if hasattr(i, 'cpu') else i for i in train_loss_list]
    valid_loss_list = [i.cpu().tolist() if hasattr(i, 'cpu') else i for i in valid_loss_list]
    train_accuracy_list = [i.cpu().tolist() if hasattr(i, 'cpu') else i for i in train_accuracy_list]
    valid_accuracy_list = [i.cpu().tolist() if hasattr(i, 'cpu') else i for i in valid_accuracy_list]

    for name, data in [
        ('train_accuracy_list', train_accuracy_list),
        ('train_loss_list', train_loss_list),
        ('train_recall_list', train_recall_list),
        ('train_precision_list', train_precision_list),
        ('train_f1_list', train_f1_list),
        ('valid_accuracy_list', valid_accuracy_list),
        ('valid_loss_list', valid_loss_list),
        ('valid_recall_list', valid_recall_list),
        ('valid_precision_list', valid_precision_list),
        ('valid_f1_list', valid_f1_list),
    ]:
        with open(os.path.join(save_path, f'model_{model_name}_{name}.json'), 'w') as f:
            json.dump(data, f, indent=2)

    plot_metrics(save_path, model_name, train_loss_list, valid_loss_list,
                 train_accuracy_list, valid_accuracy_list,
                 train_recall_list, valid_recall_list,
                 train_precision_list, valid_precision_list,
                 train_f1_list, valid_f1_list)

    return model


def plot_metrics(save_path, model_name, loss_t, loss_v, acc_t, acc_v, rec_t, rec_v, pre_t, pre_v, f1_t, f1_v):
    """Genera gráficos de métricas y los guarda"""
    plt.style.use("ggplot")

    plt.figure()
    plt.plot(loss_t, label="train_loss")
    plt.plot(loss_v, label="valid_loss")
    plt.title("Compare Loss")
    plt.xlabel("Epoch #")
    plt.ylabel("Loss")
    plt.legend(loc="upper right")
    plt.savefig(os.path.join(save_path, f'model_{model_name}_loss.png'))
    plt.close()

    plt.figure()
    plt.plot(acc_t, label="train_acc")
    plt.plot(acc_v, label="valid_acc")
    plt.title("Accuracy")
    plt.xlabel("Epoch #")
    plt.ylabel("Accuracy")
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(save_path, f'model_{model_name}_accuracy.png'))
    plt.close()

    plt.figure()
    plt.plot(rec_t, label="train_recall")
    plt.plot(rec_v, label="valid_recall")
    plt.title("Recall")
    plt.xlabel("Epoch #")
    plt.ylabel("Recall")
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(save_path, f'model_{model_name}_recall.png'))
    plt.close()

    plt.figure()
    plt.plot(pre_t, label="train_precision")
    plt.plot(pre_v, label="valid_precision")
    plt.title("Precision")
    plt.xlabel("Epoch #")
    plt.ylabel("Precision")
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(save_path, f'model_{model_name}_precision.png'))
    plt.close()

    plt.figure()
    plt.plot(f1_t, label="train_f1")
    plt.plot(f1_v, label="valid_f1")
    plt.title("F1 score")
    plt.xlabel("Epoch #")
    plt.ylabel("F1 score")
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(save_path, f'model_{model_name}_f1.png'))
    plt.close()


def main():
    args = parse_args()
    dataset_path = args.dataset
    model_path = args.model_path
    use_cuda = not args.no_cuda and torch.cuda.is_available()

    os.makedirs(model_path, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize(size=(224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_set = os.path.join(dataset_path, 'train')
    valid_set = os.path.join(dataset_path, 'valid')

    train_data = datasets.ImageFolder(train_set, transform=transform)
    valid_data = datasets.ImageFolder(valid_set, transform=transform)

    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=True
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_data, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=True
    )
    loaders = {'train': train_loader, 'valid': valid_loader}

    model = timm.create_model('resnet50', pretrained=True)
    device = torch.device('cuda' if use_cuda else 'cpu')
    model = model.to(device)

    for param in model.parameters():
        param.requires_grad = False

    model.fc = torch.nn.Sequential(
        torch.nn.Linear(2048, 256),
        torch.nn.Dropout(0.2),
        torch.nn.ReLU(),
        torch.nn.Linear(256, 64),
        torch.nn.Dropout(0.2),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 32),
        torch.nn.Dropout(0.2),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 4)
    )

    for param in model.fc.parameters():
        param.requires_grad = True

    model = model.to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(f'Entrenando con {"CUDA" if use_cuda else "CPU"}...')
    train(args.epochs, loaders, model, optimizer, criterion, use_cuda, model_path, 'ResNet50')
    print('Entrenamiento completado.')


if __name__ == '__main__':
    main()
