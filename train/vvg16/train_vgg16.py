"""
Entrenamiento de clasificación de cáncer de pecho con VGG16
Dataset: Chest CT-Scan Images (adenocarcinoma, large.cell.carcinoma, normal, squamous.cell.carcinoma)
"""

import os
import argparse
import warnings

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import BatchNormalization, Dropout, Flatten, Dense, Activation
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras import backend as K
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description='Entrenar VGG16 para clasificación de cáncer de pecho')
    parser.add_argument('--dataset', type=str, default='./Data',
                        help='Ruta al directorio del dataset (contiene train, valid, test)')
    parser.add_argument('--model-path', type=str, default='./',
                        help='Ruta donde guardar los modelos entrenados')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--patience', type=int, default=3, help='Paciencia para EarlyStopping y ReduceLROnPlateau')
    return parser.parse_args()


def f1_score(y_true, y_pred):
    """Métrica F1 para clasificación multiclase (one-hot)"""
    y_pred = K.round(K.clip(y_pred, 0, 1))
    y_true = K.round(K.clip(y_true, 0, 1))
    true_positives = K.sum(K.sum(y_true * y_pred, axis=0))
    possible_positives = K.sum(K.sum(y_true, axis=0))
    predicted_positives = K.sum(K.sum(y_pred, axis=0))
    precision = true_positives / (predicted_positives + K.epsilon())
    recall = true_positives / (possible_positives + K.epsilon())
    f1_val = 2 * (precision * recall) / (precision + recall + K.epsilon())
    return f1_val


def build_model():
    """Construye el modelo VGG16 con capas personalizadas"""
    base_model = tf.keras.applications.VGG16(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    for layer in base_model.layers[:-8]:
        layer.trainable = False

    model = Sequential()
    model.add(base_model)
    model.add(Dropout(0.5))
    model.add(Flatten())
    model.add(BatchNormalization())
    model.add(Dense(32, kernel_initializer='he_uniform'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(0.5))
    model.add(Dense(32, kernel_initializer='he_uniform'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(0.5))
    model.add(Dense(32, kernel_initializer='he_uniform'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dense(4, activation='softmax'))

    return model


def plot_metrics(history, save_path, model_name='VGG16'):
    """Genera y guarda gráficos de métricas"""
    plt.style.use("ggplot")

    metrics_config = [
        ('accuracy', 'val_accuracy', 'Accuracy', 'accuracy'),
        ('loss', 'val_loss', 'Loss', 'loss'),
        ('auc', 'val_auc', 'AUC', 'auc'),
        ('precision', 'val_precision', 'Precision', 'precision'),
        ('f1_score', 'val_f1_score', 'F1 Score', 'f1'),
    ]

    for train_key, val_key, title, filename in metrics_config:
        if train_key in history.history and val_key in history.history:
            plt.figure()
            plt.plot(history.history[train_key], label='training')
            plt.plot(history.history[val_key], label='validation')
            plt.title(f'History of {title}')
            plt.xlabel('Epochs')
            plt.ylabel(title)
            plt.legend(loc='lower right')
            plt.savefig(os.path.join(save_path, f'model_{model_name}_{filename}.png'))
            plt.close()


def main():
    args = parse_args()
    dataset_path = args.dataset
    model_path = args.model_path

    os.makedirs(model_path, exist_ok=True)

    train_dir = os.path.join(dataset_path, 'train')
    valid_dir = os.path.join(dataset_path, 'valid')
    test_dir = os.path.join(dataset_path, 'test')

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=5,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode='nearest'
    )

    valid_datagen = ImageDataGenerator(rescale=1.0 / 255)
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_dataset = train_datagen.flow_from_directory(
        directory=train_dir,
        target_size=(224, 224),
        class_mode='categorical',
        batch_size=args.batch_size
    )

    valid_dataset = valid_datagen.flow_from_directory(
        directory=valid_dir,
        target_size=(224, 224),
        class_mode='categorical',
        batch_size=args.batch_size
    )

    test_dataset = test_datagen.flow_from_directory(
        directory=test_dir,
        target_size=(224, 224),
        class_mode='categorical',
        batch_size=args.batch_size
    )

    model = build_model()

    metrics = [
        tf.keras.metrics.CategoricalAccuracy(name='accuracy'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.AUC(name='auc'),
        f1_score,
    ]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss='categorical_crossentropy',
        metrics=metrics
    )

    model_checkpoint_path = os.path.join(model_path, 'model_VGG16.h5')
    callbacks = [
        ReduceLROnPlateau(
            monitor='val_loss',
            patience=args.patience,
            verbose=1,
            factor=0.5,
            min_lr=1e-7
        ),
        ModelCheckpoint(
            model_checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=args.patience,
            verbose=1,
            restore_best_weights=True
        )
    ]

    print('Entrenando modelo VGG16...')
    history = model.fit(
        train_dataset,
        validation_data=valid_dataset,
        epochs=args.epochs,
        verbose=1,
        callbacks=callbacks
    )

    print('\nEvaluando en conjunto de test...')
    test_results = model.evaluate(test_dataset, verbose=1)
    print(f'Resultados en test: {dict(zip(model.metrics_names, test_results))}')

    plot_metrics(history, model_path, 'VGG16')
    print(f'\nModelo guardado en {model_checkpoint_path}')
    print('Entrenamiento completado.')


if __name__ == '__main__':
    main()
