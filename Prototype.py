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

    def add_points(points):
        #atualize a lista de pontos(converta de volta dos desvios e adiciona os pontos novos), depois o centroid e os desvios
        pass

    def C(proto):
        #if self.centroid == proto.centroid: return true
        #if any point is shared between the two regions return true
        pass

    def DR(proto):
        #if any point is shared between the two regions, return false
        pass

    def EQ(proto):
        #if both have the same points, return true
        pass

    def PP(proto):
        #if every point in proto is present in self, return true
        pass

    def PP_inverse(proto):
        return proto.PP(self)

    def PO(proto):
        #count the same and diferent, if at least one for each of the two is present, then returns true, else false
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