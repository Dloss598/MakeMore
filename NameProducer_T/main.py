#姓名生成器（代码参考了Karpathy的Makemore项目）
import torch
import random

#操作台
block_size = 3
vector_num = 10
neuro_num = 200
rand_seed = 42
step = 0.01

#加载数据集
words = open('names.txt', 'r').read().splitlines()
chars = sorted(list(set(''.join(words))))
stoi = {s : i for i, s in enumerate(chars)}
stoi['.'] = 0
stoi['*'] = 27
itos = {i : s for s, i in stoi.items()}
part_num = len(stoi)

#把单字符转换为token
def build_dataset(words):
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + '*':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1 :] + [ix]
    X = torch.tensor(X)
    Y = torch.tensor(Y)
    return X, Y

#分割出训练集，评估集，测试集（本程序中未使用）
random.seed(rand_seed)
random.shuffle(words)
n1 = int(0.8 * len(words))
n2 = int(0.9 * len(words))
Xtr, Ytr = build_dataset(words[: n1])
Xdev, Ydev = build_dataset(words[n1 : n2])
Xte, Yte = build_dataset(words[n2 :])

#参数部分，使用了两层感知机
g = torch.Generator().manual_seed(rand_seed)
C = torch.randn((part_num, vector_num), generator = g, requires_grad = True)
W1 = torch.randn((block_size * vector_num, neuro_num), generator = g, requires_grad = True)
b1 = torch.randn(neuro_num, generator = g, requires_grad = True)
W2 = torch.randn((neuro_num, part_num), generator = g, requires_grad = True)
b2 = torch.randn(part_num, generator = g, requires_grad = True)
parameters = [C, W1, b1, W2, b2]

def MLP(x, y):
    emb = C[x]
    h = torch.tanh(emb.view(-1, block_size * vector_num) @ W1 + b1)
    logits = h @ W2 + b2
    loss = torch.nn.functional.cross_entropy(logits, y)
    return loss

print("Start Training")

#分批次训练
for i in range(200000):
    
    if i % 10000 == 0:
        print(f'Process : {i // 2000}%')

    ix = torch.randint(0, Xtr.shape[0], (32,))
    loss = MLP(Xtr[ix], Ytr[ix])

    for p in parameters:
        p.grad = None
    loss.backward()

    lr = step * 10 if i < 100000 else step
    for p in parameters:
        p.data -= p.grad * lr

#对比损失函数，防止过拟合
losstr = MLP(Xtr, Ytr)
print(f'Training loss : {losstr}')

lossdev = MLP(Xdev, Ydev)
print(f'Validation loss : {lossdev}')

#使用训练好的参数进行生成
for _ in range(20):
    out = []
    context = [0] * block_size
    while True:
        emb = C[torch.tensor([context])]
        h = torch.tanh(emb.view(1, -1) @ W1 + b1)
        logits = h @ W2 + b2
        probs = torch.nn.functional.softmax(logits, dim = 1)
        ix = torch.multinomial(probs, num_samples = 1, generator = g).item()
        context = context[1 :] + [ix]

        if ix == 0:
            continue
        if ix == 27:
            break
        out.append(ix)

    print(''.join(itos[i] for i in out))

