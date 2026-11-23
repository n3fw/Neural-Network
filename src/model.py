import keras

class CNN:
    def __init__(self):
        self.layers = []
        self.shape = ()
        self.opt = ""
        self.metrics = []
        self.loss = ""

        self.model = None

    def add_layer(self, layer):
        self.layers.append(layer)

    def add_metrics(self, metric: str):
        self.metrics.append(metric)

    def set_layers(self, layers):
        self.layers = layers

    def set_metrics(self, metrics: list[int]):
        self.metrics = metrics

    def set_shape(self, shape: tuple[int]):
        self.shape = shape

    def set_opt(self, opt: str):
        self.opt = opt

    def set_loss(self, loss: str):
        self.loss = loss

    def build_model_sequential(self):
        if len(self.layers) < 2:
            print("ERROR::NOT::ENOUGH::LAYERS::SPECIFIED")
            return
        if self.shape == () or 0 in self.shape:
            print("ERROR::INVALID::INPUT_SHAPE")
            return
        if self.opt == "" or self.metrics == [] or self.loss == "":
            print("ERROR::INVALID::COMPILATION::OPTIONS")
            return

        input = keras.layers.Input(shape = self.shape)
        self.model = keras.models.Sequential()
        self.model.add(input)
        for layer in self.layers:
            self.model.add(layer)

        self.model.compile(
            optimizer = self.opt,
            metrics = self.metrics,
            loss = self.loss
        )

    def build_model_residual(self, mismatch: bool = True):
        if len(self.layers) < 2:
            print("ERROR::NOT::ENOUGH::LAYERS::SPECIFIED")
            return
        if self.shape == () or 0 in self.shape:
            print("ERROR::INVALID::INPUT_SHAPE")
            return
        if self.opt == "" or self.metrics == [] or self.loss == "":
            print("ERROR::INVALID::COMPILATION::OPTIONS")
            return

        inputs = keras.layers.Input(shape=self.shape)
        x = inputs
        shortcut = inputs  # Mémorise l'entrée du groupe de blocs en cours
        block_has_conv = False

        for i, layer in enumerate(self.layers):
            is_pooling = isinstance(layer, (keras.layers.MaxPooling2D, keras.layers.AveragePooling2D, keras.layers.GlobalAveragePooling2D))

            # Si on atteint un Pooling après un groupe convolutif, on ferme le bloc résiduel avant de réduire la taille
            if is_pooling and block_has_conv:
                if x.shape[1:] == shortcut.shape[1:]:
                    x = keras.layers.add([x, shortcut])
                elif mismatch and len(x.shape) == 4:
                    proj = keras.layers.Conv2D(x.shape[-1], (1, 1), padding="same", use_bias=False)(shortcut)
                    x = keras.layers.add([x, proj])
                x = keras.layers.Activation("relu")(x)
                block_has_conv = False

            # Si c'est la dernière Conv2D avant un Pooling, on retire son activation pour l'appliquer APRÈS le add
            next_is_pooling = (i + 1 < len(self.layers)) and isinstance(
                self.layers[i + 1],
                (keras.layers.MaxPooling2D, keras.layers.AveragePooling2D, keras.layers.GlobalAveragePooling2D)
            )

            if isinstance(layer, keras.layers.Conv2D):
                if not block_has_conv:
                    shortcut = x
                block_has_conv = True
                if next_is_pooling and hasattr(layer, "activation"):
                    layer.activation = keras.activations.linear
                x = layer(x)
            else:
                x = layer(x)

            # Après un Pooling, on réinitialise le point de départ du prochain groupe résiduel
            if is_pooling:
                shortcut = x

        self.model = keras.models.Model(inputs=inputs, outputs=x)
        self.model.compile(
            optimizer=self.opt,
            metrics=self.metrics,
            loss=self.loss
        )

    def model_summary(self):
        if self.model == None:
            print("The model wasn't built yet")
        else:
            self.model.summary()

    def fit_model(
            self,
            batch_size: int,
            epochs: int,
            x_train,
            y_train,
            x_test,
            y_test,
            callbacks = None
        ):
        history = self.model.fit(x_train, y_train, batch_size = batch_size, epochs = epochs, validation_data = (x_test, y_test), callbacks = callbacks)
        return history.history

    def predict_model(self, data):
        return self.model.predict(data)

    def print_parameter(self):
        print("Metrics:", self.metrics)
        print("Loss:", self.loss)
        print("Optimizer:", self.opt)

    def save_model(self, filename: str | None = "model.keras"):
        self.model.save(filename)