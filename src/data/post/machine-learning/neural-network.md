---
publishDate: 2017-09-12T13:32:20+03:00
title: 'Neural Network based on Mathematics'
excerpt: 'Perceptron의 출력을 구하는 식에서 출발해 softmax와 cross-entropy를 쓰는 경우의 backpropagation을 유도한다.'
author: 'Woohyun Kim'
category: 'AI'
tags:
  - 'mnist'
  - 'neural-network'
  - 'nn'
  - 'cnn'
language: ko
---

## 1. Universal Approximation Theorem

임의의 연속함수 $F(x)$가 주어졌을 때, 다음과 같은 형태의 함수 $f(x)$로 $F(x)$에 얼마든지 가깝게 근사할 수 있다.

$$
f(x) = \sum_{i=1}^{N} v_i \,\Phi(w_i^T x + b_i)
$$

여기서는 $x \in [0,1]^n$이고, $\Phi$는 유계인 연속 단조증가함수라 하자. 단, 상수함수는 제외한다. 그러면 임의의 $\epsilon > 0$에 대하여 이 범위의 모든 $x$에서

$$
|F(x)-f(x)| < \epsilon
$$

을 만족하는 자연수 $N$, 실수 $v_i$, $b_i$와 vector $w_i$가 존재한다. 특히 $\Phi$가 sigmoid 함수인 경우를 [시벤코 정리](https://ko.wikipedia.org/wiki/%EC%8B%9C%EB%B2%A4%EC%BD%94_%EC%A0%95%EB%A6%AC)라고 한다.

즉, hidden layer가 하나뿐이어도 충분히 많은 perceptron을 사용하면 $F(x)$에 근사하는 함수를 만들 수 있다는 뜻이다. 그렇다면 Neural Network에서 $w_i$와 $b_i$는 어떻게 구할까?

[Wikipedia](https://en.wikipedia.org/wiki/Universal_approximation_theorem) · [The Universal Approximation Theorem for Neural Networks](https://mcneela.github.io/post/universal-approximation-theorem/)

## 2. Single perceptron

먼저 표기부터 정하자. $d$번째 layer에 있는 $i$번째 neuron의 출력을 다음과 같이 쓰겠다.

$$
x_i^{(d)}
$$

<img src="/assets/projects/neural-network/perceptron.JPG" alt="입력 layer의 각 출력과 다음 layer의 첫 번째 neuron을 잇는 weight와 bias" width="571" height="491" />

그림에서는 첫 번째 neuron에 연결된 weight를 표시했다. 이를 $i$번째 neuron에 대해 일반화하면 다음과 같다.

$$
x_i^{(1)}
= f\left(\sum_{j=1}^N w_{i,j}^{(1)} x_j^{(0)} + b_i^{(1)}\right)
$$

여기서 $f$는 activation function이다. 편의상 $f$에 입력하는 값을 $z_i^{(1)}$이라 하자.

$$
z_i^{(1)} = \sum_{j=1}^N w_{i,j}^{(1)} x_j^{(0)} + b_i^{(1)}
$$

그러면 $f(z_i^{(1)}) = x_i^{(1)}$이고, 한 layer의 출력을 vector로 나타내면 $f(\vec z) = \vec x$로 간단히 쓸 수 있다.

이처럼 이전 layer의 출력으로 다음 layer의 출력을 차례로 계산하는 과정을 **forward propagation**이라 한다. 이때 $z_i^{(1)}$을 구하는 데 사용한 값이 이전 layer의 $x_j^{(0)}$임을 기억해 두자.

## 3. Loss function

위 그림에서 첫 번째 layer가 output layer라면 $x_i^{(1)}$은 예측값이다. 정답 $t_i$와 예측값 $x_i^{(1)}$ 사이의 오차를 loss function $J$로 나타내 보자.

예측값을 정답에 가깝게 만들려면 weight $w$와 bias $b$를 얼마만큼 바꿔야 할까? 각각을 조금씩 바꿨을 때 $J$가 얼마나 변하는지 알면 다음과 같이 update할 수 있다. $\mu$는 learning rate이다.

$$
\begin{aligned}
w &\leftarrow w - \mu \frac{\partial J}{\partial w} \\
b &\leftarrow b - \mu \frac{\partial J}{\partial b}
\end{aligned}
$$

예를 들어 mean squared error는 제곱 오차의 합을 $N$으로 나눈 값이다. 여기서는 미분을 간단히 하기 위해 제곱 오차의 합을 2로 나눈 식을 쓰겠다.

$$
J = \frac{1}{2}\sum_{i=1}^N(t_i-x_i)^2
$$

한 성분에 대해서만 그려 보면 아래와 같다.

![예측값 x가 정답 t에 가까워질수록 기울기가 작아지는 제곱 오차 함수](/assets/projects/neural-network/mse.JPG)

모든 $x_i$가 $t_i$와 같아지면 $J=0$이다. 그림을 보면 $x$가 $t$에 가까워질수록 기울기의 절댓값도 작아진다. 예를 들어 $x>t$인 구간에서는 기울기가 양수이므로, $x$를 줄이는 방향으로 움직여야 $J$가 작아진다.

## 4. Activation functions

앞에서 보았던 $\Phi$의 예로 sigmoid가 있다. 이 외에도 Neural Network에서 자주 사용하는 activation function을 몇 가지 살펴보자.

### Sigmoid

![입력값이 증가하면 0에서 1로 완만하게 증가하는 sigmoid 함수](/assets/projects/neural-network/sigmoid.JPG)

$$
f(x) = \frac{1}{1+e^{-x}}
$$

이 함수를 미분하면 그 결과를 다시 $f(x)$로 표현할 수 있다.

$$
\begin{aligned}
\frac{df}{dx}
&= -(1+e^{-x})^{-2}(-e^{-x}) \\
&= \frac{1}{1+e^{-x}}\frac{e^{-x}}{1+e^{-x}} \\
&= f(x)\big(1-f(x)\big)
\end{aligned}
$$

### ReLU

![음수 구간에서는 0이고 양수 구간에서는 입력값과 같은 ReLU 함수](/assets/projects/neural-network/relu.JPG)

$$
f(x)=\begin{cases}
0 & x \le 0 \\
x & x > 0
\end{cases}
\qquad
\frac{df}{dx}=\begin{cases}
0 & x < 0 \\
1 & x > 0
\end{cases}
$$

$x=0$에서는 좌우의 기울기가 달라 미분할 수 없다.

### Softmax

$$
f(\vec x)_i = \frac{e^{x_i}}{\sum_{j=1}^{N} e^{x_j}}
$$

Softmax는 분모에 모든 성분이 들어간다. 이 점에 주의해서 아래의 미분을 살펴보자.

## 5. Back propagation

실제 network에는 여러 layer가 있고 각 layer에는 여러 neuron이 있다. 첫 번째 layer의 weight 하나를 바꾸더라도 그 영향은 다음 layer의 여러 neuron을 거쳐 최종 출력에 전달된다.

예를 들어 $w_{1,1}^{(1)}$에 대한 $J$의 편미분을 구하려면 이 weight가 최종 출력에 영향을 미치는 경로를 모두 고려해야 한다. 다른 weight와 bias에 대해서도 매번 처음부터 계산한다면 계산량이 상당히 클 것이다.

아래 그림처럼 출력을 구한 순서를 거꾸로 따라가면서 chain rule을 적용하면, 한 번 구한 편미분을 이전 layer의 여러 계산에 다시 사용할 수 있다.

<img src="/assets/blog/backprop.svg" alt="첫 번째 layer의 출력에서 두 번째 layer의 입력과 출력, 손실 J로 이어지는 계산과 그 역순으로 전달되는 미분값" width="600" height="148" />

### Cross-entropy

Output layer를 $d$번째 layer라 하고, loss function으로 cross-entropy를 사용하는 경우를 생각해 보자. $t$는 정답 vector이고 $\sum_i t_i=1$이다.

$$
J = -\sum_{i=1}^N t_i \log x_i^{(d)}
$$

**ⓐ 출력에 대한 편미분**

잠시 layer 번호를 생략하자. $x_k$로 편미분하면 합에서 $k$번째 항만 남는다.

$$
\frac{\partial J}{\partial x_k} = -\frac{t_k}{x_k}
$$

<img src="/assets/blog/softmax-paths.svg" alt="Softmax 입력 하나가 모든 출력에 영향을 주고, 각 출력이 다시 J에 영향을 주는 경로" width="540" height="226" />

**ⓑ Softmax 입력에 대한 편미분**

위 그림에서 $d=2$라 하자. $z_k^{(2)}$가 변하면 $x_k^{(2)}$뿐만 아니라 다른 모든 $x_i^{(2)}$도 변한다. 따라서 $\partial J / \partial z_k^{(2)}$를 구하려면 모든 $x_i^{(2)}$를 거쳐 전달되는 변화율을 더해야 한다.

**ⓒ $i=k$인 경우와 $i\ne k$인 경우**

다시 layer 번호를 생략하고 chain rule을 적용해 보자.

$$
\begin{aligned}
\frac{\partial J}{\partial z_k}
&= \sum_i \textcolor{red}{\frac{\partial J}{\partial x_i}}
             \textcolor{blue}{\frac{\partial x_i}{\partial z_k}} \\
&= \sum_{i\ne k} \frac{\partial J}{\partial x_i}
                  \frac{\partial x_i}{\partial z_k}
  + \frac{\partial J}{\partial x_k}
    \frac{\partial x_k}{\partial z_k}
\end{aligned}
$$

$\textcolor{red}{\partial J/\partial x_i}$는 ⓐ에서 이미 구했다. 이제 $\textcolor{blue}{\partial x_i/\partial z_k}$를 구하면 된다. Softmax의 분모를 $S$라 두자.

$$
x_i = \frac{e^{z_i}}{S}, \qquad S = \sum_j e^{z_j}
$$

**i) $i=k$인 경우**

분자와 분모 모두 $z_k$의 함수이다.

$$
\begin{aligned}
\frac{\partial x_k}{\partial z_k}
&= \frac{e^{z_k} S - e^{z_k}e^{z_k}}{S^2} \\
&= \frac{e^{z_k}}{S}\frac{S-e^{z_k}}{S} \\
&= x_k(1-x_k)
\end{aligned}
$$

**ii) $i\ne k$인 경우**

분모에만 $z_k$가 들어 있다.

$$
\begin{aligned}
\frac{\partial x_i}{\partial z_k}
&= \frac{0 \cdot S - e^{z_i}e^{z_k}}{S^2} \\
&= -x_i x_k
\end{aligned}
$$

이제 ⓒ의 식에 대입해서 정리해 보자.

$$
\begin{aligned}
\frac{\partial J}{\partial z_k}
&= \sum_{i\ne k} \left(-\frac{t_i}{x_i}\right)(-x_i x_k) \\
&\quad + \left(-\frac{t_k}{x_k}\right)x_k(1-x_k) \\
&= x_k\sum_{i\ne k} t_i + t_k(x_k-1) \\
&= x_k\sum_i t_i - t_k \\
&= x_k - t_k
\end{aligned}
$$

이를 vector로 나타내면 다음과 같다.

$$
\nabla_{\vec z} J = \vec x - \vec t
$$

### 이전 layer로 미분값 전달하기

**ⓓ $d$번째 layer의 입력**

$w$, $b$에 대해 미분하기 전에 2절에서 정의한 $z_i^{(1)}$을 임의의 layer $d$에 대해 다시 써 보자.

$$
z_i^{(d)} = \sum_j w_{i,j}^{(d)} x_j^{(d-1)} + b_i^{(d)}
$$

**ⓔ Weight에 대한 편미분**

$$
\frac{\partial J}{\partial w_{i,j}^{(d)}}
= \textcolor{red}{\frac{\partial J}{\partial z_i^{(d)}}}
  \cdot \textcolor{blue}{\frac{\partial z_i^{(d)}}{\partial w_{i,j}^{(d)}}}
$$

첫 번째 항은 output layer의 경우 ⓒ에서 이미 구했다. 두 번째 항은 ⓓ의 식에서 $w_{i,j}^{(d)}$에 곱해진 값, 즉 이전 layer의 출력 $x_j^{(d-1)}$이다.

$$
\frac{\partial J}{\partial w_{i,j}^{(d)}}
= \frac{\partial J}{\partial z_i^{(d)}} x_j^{(d-1)}
$$

**ⓕ Bias에 대한 편미분**

ⓓ에서 $z_i^{(d)}$를 $b_i^{(d)}$로 미분하면 1이다.

$$
\begin{aligned}
\frac{\partial J}{\partial b_i^{(d)}}
&= \frac{\partial J}{\partial z_i^{(d)}}
   \frac{\partial z_i^{(d)}}{\partial b_i^{(d)}} \\
&= \frac{\partial J}{\partial z_i^{(d)}}
\end{aligned}
$$

**ⓖ 이전 layer의 출력에 대한 편미분**

마지막으로 $x_j^{(d-1)}$에 대한 편미분을 구하자. 이 값은 다음 layer의 여러 neuron에 입력되므로 각각을 거치는 경로에 대해 합을 구한다.

$$
\begin{aligned}
\frac{\partial J}{\partial x_j^{(d-1)}}
&= \sum_i \frac{\partial J}{\partial z_i^{(d)}}
           \frac{\partial z_i^{(d)}}{\partial x_j^{(d-1)}} \\
&= \sum_i \frac{\partial J}{\partial z_i^{(d)}} w_{i,j}^{(d)}
\end{aligned}
$$

이렇게 구한 값을 이용해 이전 layer에서도 ⓑ부터 ⓖ까지의 과정을 반복할 수 있다.

단, ⓒ의 결과가 $\vec x-\vec t$로 간단해진 것은 softmax와 cross-entropy를 함께 사용했기 때문이다. 이전 layer에서는 그 layer에 사용한 activation function에 맞춰 미분해야 한다.
