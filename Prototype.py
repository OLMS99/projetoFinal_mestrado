import math
import numpy as np

class Prototype:
    def __init__(
        self,
        num_features,
        points,
        result
    ):
        self.points = points

        #calcule o centroide e os desvios dos pontos rotulados
        self.centroid = calculate_centroid(points)
        self.points = update_deviation()
        self.dimentions = num_features
        self.label = result

    def calculate_centroid(self, pontos):
        pass

    def update_centroid():
        pass

    def update_deviation():
        #atualize cada ponto na lista para ser en função do desvio
        pass

    def add_points(self, points):
        #atualize a lista de pontos(converta de volta dos desvios e adiciona os pontos novos), depois o centroid e os desvios
        pass

    def C(self, proto):
        #if self.centroid == proto.centroid: return true
        #if any point is shared between the two regions return true
        pass

    def DR(self, proto):
        #if any point is shared between the two regions, return false
        pass

    def EQ(self, proto):
        #if both have the same points, return true
        pass

    def PP(self, proto):
        #if every point in proto is present in self, return true
        pass

    def PP_inverse(self, proto):
        return proto.PP(self)

    def PO(self, proto):
        #count the same and diferent, if at least one for each of the two is present, then returns true, else false
        pass

    def proto_activation(x, proto_k, proto_conjunto):
        avg_proto = np.mean(proto_conjunto)
        denominator = proto_k - avg_proto
        numerator = np.linalg.norm(x - proto_k)
        return math.exp(-numerator/denominator)

    def normalized_proto_activation_set(x, proto_conjunto):
        act_proto_conjunto = []

        for proto_l in proto_conjunto:
            act_proto_conjunto.append(proto_activation(x, proto_l, proto_conjunto))

        dom = sum(act_proto_conjunto)
        return act_proto_conjunto/dom

    def local_loss(proto_latent, alphas):
        num_proto = len(proto_latent)
        total = 0
        for i, proto_i in enumerate(proto_latent):
            for l, proto_l in enumerate(proto_latent):
                total += alphas[i][l] * np.linalg.norm(proto_i - proto_l)
        return total

    #function presented by the professor
    def fi_embedding(self, x, proto_conjunto, positions):
        #w = normalized_proto_activation_set(x, proto_conjunto)
        #return w.dot(positions)
        pass

    def geo_loss(self, z,x):
        #num_proto = len(z)
        #total = 0
        #for i, z_i in enumerate(z):
        #    for l, z_l in enumerate(z):
        #        relation_il = np.linalg.norm(z_i - z_l) - abs(x[i] - x[l])
        #        total += relation_il * relation_il
        #return total
        pass

def define_regions(
    num_features,
    num_results,
    points,
):
    #seperate points into lists based on results, then call the class prototype to create the centroid based on the result and save
    regions = []
    prototypeRegions = [[] * num_results]
    for dataPoint in points:
        prototypeRegions[dataPoint[1]].append(dataPoint[0])

    for i, prototypeRegion in enumerate(prototypeRegions):
        regions.append(Prototype(num_features), prototypeRegion, i)

    return regions
