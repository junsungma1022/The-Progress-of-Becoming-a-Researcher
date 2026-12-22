import math
import random
from typing import Any

class Value:
    def __init__(self,data,op='',pre_node=None):
        if pre_node is None:
            pre_node = []
        self.data=data
        self.grad=0.0
        self.op=op
        self.pre_node=pre_node

    def __repr__(self):
        return f"data : {self.data}, gradient : {self.grad}"

    def __add__(self,other):
        if type(other)==float or type(other)==int:
            other=Value(other)
        return Value(self.data + other.data,op='+',pre_node=[self,other])

    def __radd__(self,other):
        return self + other

    def __mul__(self, other):
        if type(other)==float or type(other)==int:
            other=Value(other)
        return Value(self.data * other.data,op='*',pre_node=[self,other])
    def __rmul__(self, other):
        return self * other

    def __sub__(self, other):
        return self + (-1 * other)
    
    def __rsub__(self, other):
        return -1*self + other

    def tanh(self):
        return Value((math.exp(2 * self.data)-1)/(math.exp(2 * self.data)+1),op='tanh',pre_node=[self])

    def _backward(self):
        if self.op == '+':
            self.pre_node[0].grad += 1 * self.grad
            self.pre_node[1].grad += 1 * self.grad
        elif self.op == '*':
            self.pre_node[0].grad += self.pre_node[1].data * self.grad
            self.pre_node[1].grad += self.pre_node[0].data * self.grad
        elif self.op == 'tanh':
            self.pre_node[0].grad += (1 - self.data ** 2 ) * self.grad

    def backward(self,cal_order=None):
        a=0
        if cal_order == None:
            cal_order=[]
            self.grad=1.0
            a=1
        if self.pre_node == []:
            return 0
        for i in range(len(self.pre_node)):
            if self.pre_node[i] not in cal_order:
                self.pre_node[i].backward(cal_order)
                cal_order.append(self.pre_node[i])
        if a==1:
            cal_order.append(self)
            cal_order.reverse()
            for i in cal_order:
                i._backward()

class Neuron:
    def __init__(self,num):
        self.weights=[]
        self.bias=Value(0.0)
        for _ in range(num):
            self.weights.append(Value(random.uniform(-1.0,1.0)))

    def __call__(self,input_list):
        tmp=0
        for a in range(len(input_list)):
            tmp += self.weights[a]*input_list[a]
        tmp += self.bias
        output=tmp.tanh()
        return output

    def parameters(self):
        show = self.weights + [self.bias]
        return show

class Layer:
    def __init__(self,input_num,neuron_num):
        self.neurons=[]
        for _ in range(neuron_num):
            self.neurons.append(Neuron(input_num))

    def __call__(self,input_list):
        OUTPUTdata=[]
        for i in range(len(self.neurons)):
            OUTPUTdata.append([])
        for i in range(len(self.neurons)):
            OUTPUTdata[i] = self.neurons[i](input_list)
        return OUTPUTdata

    def parameters(self):
        show=[]
        for i in range(len(self.neurons)):
            show += self.neurons[i].parameters()
        return show

class MLP:
    def __init__(self,layer_structure):
        self.layers_len = len(layer_structure)
        self.layers=[]
        for i in range(len(layer_structure)-1):
            self.layers.append([])
            self.layers[i]=Layer(layer_structure[i],layer_structure[i+1])

    def __call__(self, input_list):
        connetions=input_list
        for i in range(len(self.layers)):
            connetions=self.layers[i](connetions)
        return connetions

    def parameters(self):
        show=[]
        for i in range(len(self.layers)):
            show+=self.layers[i].parameters()
        return show


if __name__=="__main__":
    a = MLP([3,4,4,1])
    # -------Target--------
    target=[Value(0.75),Value(-0.3),Value(-0.75),Value(0.5)]

    for j in range(1000):
        outcome= a([1.0,2.0,3.0]) + a([-4.0,4.7,2.0]) + a([2.3,0.0,-1.5]) + a([2.1,3.2,-1.6])
        Loss=[]
        print("outcome : " ,outcome,"\n")
        for i in range(len(outcome)):
            Loss.append([])
            Loss[i] = (target[i] - outcome[i])*(target[i] - outcome[i])
        print("Loss : " , Loss ,"\n")

        for k in range(len(a.parameters())):
                a.parameters()[k].grad = 0
        all=0
        for i in range(len(Loss)):
            all+=Loss[i]
        all.backward()
        for k in range(len(a.parameters())):
            a.parameters()[k].data -= 0.01 * a.parameters()[k].grad

    print("---------END----------")
    print(outcome)





# for j in range(1000):
#     outcome= a([1.0,2.0,3.0])
#     Loss=[]
#     print("outcome : " ,outcome,"\n")
#     for i in range(len(outcome)):
#         Loss.append([])
#         Loss[i] = (target[i] - outcome[i])*(target[i] - outcome[i])
#     print("Loss : " , Loss ,"\n")

#     for k in range(len(a.parameters())):
#             a.parameters()[k].grad = 0
#     all=0
#     for i in range(len(Loss)):
#         all+=Loss[i]
#     all.backward()
#     for k in range(len(a.parameters())):
#         a.parameters()[k].data -= 0.01 * a.parameters()[k].grad

# print("---------END----------")
# print(outcome)

# print(a.parameters())
# outcome.backward()
# print(a.parameters())
# print(outcome)




# a = Layer(3,4)
# out1 = a([1.0,2.0,3.0])
# print(out1)
# out2 = a([5.0,6.0,7.0])
# print(out2)
# print(a.parameters())
# print(out1 is out2)
# print(len(a.parameters()))