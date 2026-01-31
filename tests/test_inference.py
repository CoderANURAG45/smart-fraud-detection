from inference.model import predict

if __name__ == "__main__":
    text = "CEO requesting gift cards urgently."
    result = predict(text)
    print(result)
