import NeuralNetwork as NN
import CartPoleDQN as CartPole
import MiniUNet

from sklearn.datasets import load_iris
from sklearn.decomposition import PCA, IncrementalPCA
import numpy as np
import torch
import gymnasium as gym

#case 1: classification
#PCA
"""
model = NN.IrisClassifier(input_dim=4, hidden_dim=16, num_classes=3)
X_train, y_train, X_val, y_val, X_test, y_test, iris = NN.preparations()
train_losses, val_accuracies = NN.train(model, X_train, y_train, X_val, y_val, 0.01, False)
NN.evaluate(model, X_test, y_test, iris, True)

X_dataset = load_iris()
classe_nomes = X_dataset.target_names
X_dataset = X_dataset.data.astype(np.float32)

model_predictions = []
model_predictions.append(X_dataset)

model.eval()
with torch.no_grad():
    pred = model(torch.tensor(X_dataset))
    _, predicted = torch.max(pred, 1)
    model_predictions.append([predicted])
model.train()

#[0] -> X [1] -> y
#print(model_predictions)

PCAcase1 = PCA(n_components=len(classe_nomes))
PCAcase1.fit(model_predictions[0])
print(PCAcase1.explained_variance_ratio_)
print(PCAcase1.singular_values_)
"""
#case 2: Reinforcement Learning
#online PCA

"""
agent = CartPole.CartPoleDQN(seed=42)
agent.setup()

agent.train(total_timesteps=20_000, eval_freq=2_000)

print(agent.evaluate(episodes=20,render=True))

action = agent.predict(np.array([0.01, -0.02, 0.03, 0.01]))
print(action, agent.predict_action_probs(np.array([0.01, -0.02, 0.03, 0.01])))

PCAcase2 = IncrementalPCA(n_components=2, batch_size=100)
test_env = gym.make("CartPole-v1")
test_env.action_space.seed(agent.seed)
episodes = 2
prototypeRLarray = []
for _ in range(episodes):
    obs, _ = test_env.reset()
    done = False
    action = None
    while not done:
        action = agent._select_action(obs)
        #prototypeRL.append(float(action))
        prototypeRLarray.append(obs)
        obs, reward, terminated, truncated, _ = test_env.step(action)
        done = terminated or truncated

test_env.close()

PCAcase2.fit(np.stack(prototypeRLarray,axis=0))
print(PCAcase2.explained_variance_ratio_)
print(PCAcase2.singular_values_)
"""

#case 3: Image segmentation
#TODO: faça essa merda funcionar
MiniUNet.create_test_subject()