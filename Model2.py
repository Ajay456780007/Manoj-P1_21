import numpy as np
import pandas as pd
from keras.layers import Input, Dense, Flatten, GRU, MultiHeadAttention
from keras.models import Model
from keras.optimizers import Adam
from Sub_Functions.Evaluate import main_est_parameters


def AUTOENCODER_ATT(x_train, x_test, y_train, y_test, epochs, DB, save="False"):
    num_classes = len(np.unique(y_train))

    x_train = np.expand_dims(x_train, axis=2)
    x_test = np.expand_dims(x_test, axis=2)

    input_shape = x_train.shape[1:]

    inputs = Input(shape=input_shape)

    x = GRU(64, activation="relu", return_sequences=True)(inputs)
    x = GRU(32, activation="relu", return_sequences=True)(x)

    x = MultiHeadAttention(num_heads=2, key_dim=32)(x)

    x = Flatten()(x)

    encoded = Dense(64, activation="relu")(x)
    encoded = Dense(32, activation="relu")(encoded)

    decoder = Dense(64, activation="relu")(encoded)
    decoder = Dense(x_train.shape[1], activation="sigmoid", name="reconstruction")(decoder)

    cls = Dense(64, activation="relu")(encoded)
    cls = Dense(32, activation="relu")(cls)
    output = Dense(num_classes, activation="softmax", name="classification")(cls)

    model = Model(inputs=inputs, outputs=[decoder, output])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss={
            "reconstruction": "mse",
            "classification": "sparse_categorical_crossentropy"
        },
        metrics={
            "classification": "accuracy"
        }
    )

    model.fit(
        x_train,
        {
            "reconstruction": x_train[:, :, 0],
            "classification": y_train
        },
        batch_size=32,
        epochs=epochs
    )

    _, pred = model.predict(x_test)

    pred = np.argmax(pred, axis=1)

    metrics = main_est_parameters(y_test, pred)

    return metrics
