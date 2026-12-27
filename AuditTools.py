import math
import numpy as np

def proto_activation(x, proto_k, proto_conjunto):
    avg_proto = np.mean(proto_conjunto)
    denominator = proto_k - avg_proto
    numerator = np.linalg.norm(x - proto_k)
    return math.exp(-numerator/denominator)

def normalized_proto_activation_set(x,proto_k, proto_conjunto):
    act_proto_conjunto = []

    for proto_l in proto_conjunto:
        act_proto_conjunto.append(proto_activation(x,proto_l,proto_conjunto))

    dom = sum(act_proto_conjunto)
    return act_proto_conjunto/dom

def local_loss():
    pass

def MDP_loss():
    pass

#to be determined the fucntions \fi and \psi
def rec_loss(x):
    pass

def geo_loss(z,x):
    pass

def Qza(Q,z,a):
    pass

def h(z,q,tau):
    pass