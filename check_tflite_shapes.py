import tensorflow as tf


def main():
    interpreter = tf.lite.Interpreter(model_path="models/model.tflite")
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    print("input", inp["shape"], inp["dtype"])
    print("output", out["shape"], out["dtype"])


if __name__ == "__main__":
    main()
