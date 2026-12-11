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
            callbacks = None,
            class_weight = None,
            verbose = "auto"
        ):
        history = self.model.fit(x_train, y_train, batch_size = batch_size, epochs = epochs, validation_data = (x_test, y_test), callbacks = callbacks,
                                 class_weight = class_weight, verbose = verbose)
        return history.history

    def predict_model(self, data):
        return self.model.predict(data)

    def print_parameter(self):
        print("Metrics:", self.metrics)
        print("Loss:", self.loss)
        print("Optimizer:", self.opt)

    def save_model(self, filename: str | None = "model.keras"):
        self.model.save(filename)