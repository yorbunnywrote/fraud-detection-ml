from fraudscore.serving import Scorer
model = Scorer('artifacts')
payment = {'transaction': {'TransactionAmt': 125.0, 'TransactionDT': 13500000, 'ProductCD': 'W'}}
print(model.model_version)
print(model.score([payment])[0])
