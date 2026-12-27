This project is related to the dissertation paper made on Pontificia Universidade Católica do Rio de Janeiro(PUC-Rio), which involves techniques of reduction of dimensionality and turn classification models, RL models and computer vision models auditable and explainable via prototypes

## instalation

the tools developed are expected to be importable as a python library, so downloading the files and using the command in the source code you wanna use:
```
import pathtofolder/AuditarAI as AuditarAI
```

The implemented methods and their current state in the most updated version can be seen in the table below

| Method | Completion | interpretability |
|--------|------------|------------------|
| PCA | Incomplete | HIGH |
| Online Kernel PCA | Incomplete | MEDIUM |
| Dictionary prototype | Incomplete | VERY HIGH |
| Model of probabilistic states | Incomplete | HIGH |
| Proto-based approach from the dissertation | Incomplete | ??? |

## Estructure

```

```

# Tests and Reproduction

the model of classification (NeuralNetwork.py) is trained on iris dataset
the model of RL (cartPoleDQN.py) is trained on the CartPole scenario available on Gymnasium
the model of Computer Vision is trained on the CORe50


## Declaration Related to any AI usage in the project

A genAI model was used to generated models for testing of the techniques, the generated code can be found in the files CartPoleDQN.py, MiniUNet.py and NeuralNetwork.py, the model used was Qwen 3.6 with 35 Billion neurons available in a free version on the browser Brave