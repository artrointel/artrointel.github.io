---
publishDate: 2020-02-28T20:32:20+03:00
title: 'Efficient blur rendering'
excerpt: 'Gaussian blur를 두 번의 render pass로 나누고, downscaling으로 GPU 연산량을 줄이는 방법.'
author: 'Woohyun Kim'
category: 'Graphics'
tags:
  - 'Gaussian'
  - 'Blur'
  - 'Real-time'
  - 'Rendering'
language: ko
translatedFrom: en
translations:
  ko: 'efficient-blur-rendering-ko'
  en: 'efficient-blur-rendering'
---

게임이나 영화에서 흔히 보는 blur 효과는 모바일 UI에도 많이 쓰인다. 특히 Apple 제품을 쓰다 보면 어렵지 않게 찾아볼 수 있다.

그런데 GPU로 처리하더라도 blur는 비용이 큰 post-processing 효과다. 실시간으로 화면을 그려야 한다면 이 비용을 어떻게 줄일 수 있을까?

## Blur rendering 순서

일반적인 blur render pass를 살펴보자.

1. Blur를 적용할 texture를 입력으로 받는다.
2. 세로 방향으로 blur를 적용해 크기를 줄인 FBO1에 그린다.
3. FBO1의 color texture를 읽어 가로 방향으로 blur를 적용하고, 같은 크기의 FBO2에 그린다.
4. FBO2의 color texture를 원래 크기로 확대한다.

가로 방향을 먼저 처리해도 된다. 여기서는 FBO를 예로 들었지만 다른 방식으로 render-to-texture(RTT)를 구현해도 된다.

<img src="/assets/img/blur-renderpass.png" alt="왼쪽부터 입력 texture, 첫 번째 pass를 거친 FBO1, 두 번째 pass를 거친 FBO2" width="558" height="197" />

Fragment shader는 간단하다. 중심 texel을 한 번 읽고, `uTexelOffset` 방향으로 양쪽에서 같은 거리만큼 떨어진 texel을 하나씩 읽는다.

```glsl
// Fragment shader
void main(void) {
    // ...
    vec4 blurColor = texture(sInputTexture, vUv) * uWeights[0];
    // The CPU sets uBlurRadius according to the downscaling ratio.
    for (int i = 1; i < uBlurRadius; ++i) {
        vec2 offset = uTexelOffset * float(i);
        blurColor += texture(sInputTexture, vUv + offset) * uWeights[i];
        blurColor += texture(sInputTexture, vUv - offset) * uWeights[i];
    }
    // ...
}
```

두 pass 사이에 의존성이 있는데도 이 방법이 효율적인 이유는 두 가지다.

- GPU에서 texture를 축소하고 다시 확대하는 비용이 비교적 작다.
- Gaussian kernel은 가로와 세로로 분리해서 계산할 수 있다.

축소했다가 확대하는 것만으로도 어느 정도 blur 효과가 난다. 게다가 FBO가 작아지면 fragment shader를 실행할 횟수도 줄어든다.

## Blur radius와 downscaling

Blur radius가 커지면 그만큼 주변 texel을 더 읽어야 하므로 shader의 반복 횟수가 늘어난다. 그런데 radius가 아무리 크더라도 그만큼 전부 반복해야 할까?

앞에서 본 것처럼 downscaling으로도 blur 효과를 얻을 수 있다. 따라서 반복 횟수를 늘리기에 앞서 어디까지 해상도를 낮출 수 있는지 살펴보자. Radius를 바꿔 가며 적당한 비율을 찾을 수도 있고, kernel 함수와 downscaling ratio의 관계를 이용해 계산할 수도 있다.

Gaussian kernel을 사용했을 때는 FHD 화면 기준으로 fragment shader에서 4~32회 정도의 texture sampling으로도 다양한 radius에서 잘 동작했다. 입력한 radius가 크다고 해서 항상 sampling 횟수가 많아지는 것은 아니다. 실제 횟수는 축소한 뒤의 kernel 크기에 따라 달라진다.

나는 해상도를 줄인 비율만큼 radius도 줄이고, 그 값으로 Gaussian kernel의 $\sigma$를 계산했다. 아래 예제에서 `maxIteration`을 32로 두면 저장할 가중치는 최대 32개다.

앞의 shader에는 `mWeights`에 저장한 가중치 수를 `uBlurRadius`로 넘긴다. 이 값이 $n$이면 중심에서 한 번, 양쪽에서 각각 $n-1$번씩 읽으므로 한 번의 pass에서 fragment당 texture fetch 횟수는 $2n-1$이다.

```java
// CPU pseudocode. Both radius and maxIteration are positive.
void determineKernel(float radius, int maxIteration) {
    mDownscaleRatio = 1;
    while (radius > maxIteration) {
        mDownscaleRatio *= 2;
        radius *= 0.5f;
    }
    mGaussianRadius = radius;
    setGaussianKernel();
}

void setGaussianKernel() {
    final double s = mGaussianRadius / Math.sqrt(2.0 * Math.log(255.0));
    final double c1 = 1.0 / (Math.sqrt(2.0 * Math.PI) * s);
    final double c2 = -1.0 / (2.0 * s * s);

    int count = (int) Math.ceil(mGaussianRadius);
    double sum = 0.0;
    for (int i = 0; i < count; ++i) {
        mWeights[i] = (float) (c1 * Math.exp(i * i * c2));
        sum += (i == 0 ? mWeights[i] : 2.0 * mWeights[i]);
    }
    for (int i = 0; i < count; ++i) {
        mWeights[i] /= sum;
    }
}
```

## Input texture의 mipmap

첫 번째 pass에서는 원본 texture를 작은 buffer에 그린다. 이때 aliasing이 생길 수 있으므로 input texture에 trilinear filtering을 적용한다.

Input texture에 그리는 작업이 끝난 뒤 mipmap을 생성하고, `MIN_FILTER`를 `LINEAR_MIPMAP_LINEAR`로 설정한다.

## Weighted arithmetic mean을 이용한 sampling

Radius를 pixel 단위로 지정하면 blur가 어디까지 적용될지 짐작하기 쉽다. 앞의 shader는 이 범위 안에서 texel을 하나씩 읽었다.

그런데 인접한 두 texel의 가중치를 알고 있다면, 그 비율에 맞춰 두 texel 사이를 한 번만 읽어도 된다. Linear filtering으로 두 값의 가중평균을 구하고 여기에 두 가중치의 합을 곱하면 된다. 이렇게 하면 반복 횟수를 절반 가까이 줄일 수 있다. 다만 texel을 건너뛸 때는 aliasing이 생기지 않는지 확인해야 한다.

## 화면 가장자리 처리

화면 가장자리에서는 kernel의 일부가 texture 밖으로 나간다. 이때는 대개 `MIRRORED_REPEAT`를 사용하면 가장자리에 생기는 artifact를 줄일 수 있다.

## 성능과 품질의 trade-off

성능과 품질 사이의 trade-off를 이해하지 못하면 만족스러운 결과를 얻기 어렵다.
