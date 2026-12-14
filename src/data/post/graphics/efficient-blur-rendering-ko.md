---
publishDate: 2020-02-28T20:32:20+03:00
title: "Efficient blur rendering"
excerpt: "실시간 blur rendering 알고리즘의 주요 사항 소개"
author: "Woohyun Kim"
category: "Graphics"
tags:
  - "Gaussian"
  - "Blur"
  - "Real-time"
  - "Rendering"
language: ko
translations:
  ko: "efficient-blur-rendering-ko"
  en: "efficient-blur-rendering"
---

## 실시간 rendering을 위한 Efficient Blur

사용자 경험이 중요한 산업에서는 blur rendering을 다양한 형태로 사용한다.\
많은 게임과 영화, Mobile platform에서도 blur rendering을 찾아볼 수 있다. 특히 Apple 제품 대부분에서 쉽게 찾아볼 수 있다.\
그런데 GPU를 이용한 blur rendering은 post processing으로 수행하기에 비용이 크다. 따라서 실시간 rendering을 하는 경우에는 blur를 효율적으로 구현할 필요가 있다.

잘 알려진 blur rendering pass는 다음과 같다.

1. Blur rendering에 사용할 texture 입력
2. Downscaling한 FBO1(또는 RTT)에 세로/가로 방향으로 blur rendering
3. FBO1의 color texture를 입력으로 받아 downscaling한 FBO2(또는 RTT)에 가로/세로 방향으로 blur rendering
4. FBO2를 upscaling (FBO2의 color texture를 결과로 사용)

<img src="/assets/img/blur-renderpass.png" />

Blur shader는 상당히 단순하다.
```glsl
   // in fragment shader,
   void main(void) {
	// ...
	vec4 blurColor = texture(sInputTexture, vUv) * uWeights[0];
		for(int i = 0; i < uBlurRadius; i++) { // note that this uBlurRadius should be determined by CPU with downscaling ratio.
			blurColor += texture(sInputTexture, vUv + uTexelOffset*float(i)) * uWeights[i];
			blurColor += texture(sInputTexture, vUv - uTexelOffset*float(i)) * uWeights[i];
		}
	// ...
   }

```

위의 blur rendering pass 사이에 의존성이 있기는 하지만, 기본적으로 성능 면에서 중요한 점은 두 가지이다.

- GPU를 이용해 적은 비용으로 downscaling과 upscaling을 하는 것
- 수학적 최적화를 바탕으로 세로와 가로 방향의 blur render pass를 분리하는 것

이를 바탕으로 blur를 효율적으로 처리하려면 downscaling ratio와 fragment shader의 for loop 반복 횟수에 따라 blur의 'radius'를 적절히 조절해야 한다.\
Downscaling과 upscaling은 그 자체로도 blur 효과가 있고, FBO의 크기도 줄여 준다.

Downscaling을 많이 할수록 blur 효과가 커지고,\
color buffer의 크기가 작을수록 fragment stage에서의 비용이 줄어든다.

---

## Essential Features

### Downscaling한 buffer를 이용한 texture fetch 연산 감소

수학적으로 보면 blur shader의 for loop 반복 횟수는 blur radius에 따라 늘어나야 한다.\
즉, 입력한 radius가 클수록 GPU 비용이 증가한다는 것이다.\
그렇다고 GPU가 아주 큰 radius만큼 반복 연산을 할 필요는 없다. 큰 radius는 downscaling으로도 처리할 수 있다.

따라서 가장 중요한 것은 반복 횟수를 늘리기보다 가능한 한 많이 downscaling하는 것이다.\
이러한 tuning은 radius를 바꿔 가며 경험적으로 할 수도 있고, downscaling ratio와 kernel 함수 사이의 수학적 관계를 이용할 수도 있다.

Gaussian kernel을 사용했을 때 FHD 화면 기준으로 fragment shader에서 4~32회의 texture sampling만으로도 다양한 범위의 radius에서 잘 동작했다.\
Radius가 크다고 해서 sampling 횟수가 항상 많은 것은 아니다. Sampling 횟수는 kernel 계산에 따라 결정된다.\
나는 Gaussian kernel의 sigma를 계산할 때와 downsampling ratio를 정할 때 'radius'를 같은 비율로 사용했다.

```cpp
  void determineKernel(float radius, int maxIteration = 32) {
    // make proper downscaling ratio & radius like this;
	while(radius < maxIteration) {
		mDownscaleRatio *= 2.0;
		radius *= 0.5;
	}
	mGaussianRadius = radius;
	setGaussianKernels();
  }

  void setGaussianKernel() {
	final float s = mGaussianRadius / Math.sqrt(2.0f * Math.log(255.0f));
	final float c1 = 1.0f / (Math.sqrt(2.0f * PI) * s);
	final float c2 = -1.0f / (2.0f * s * s);

	float sum = 0.0f;
	for(int i = 0; i < mGaussianRadius; i++) {
		mWeights[i] = c1 * Math.pow(e, i*i*c2);
		sum += (i == 0 ? mWeights[i] : 2.0f * mWeights[i]);
	}

	for(int i = 0; i < mGaussianRadius; i++)
		mWeights[i] /= sum; // normalization
  }
```

#### Input texture의 Mipmapping

첫 번째 blur render pass에서 visual artifact를 없애려면 input texture에 trilinear filtering을 해야 한다. Downscaling한 buffer에 rendering하기 때문이다.\
다시 말해 input texture의 MIN_FILTER는 LINEAR_MIPMAP_LINEAR여야 한다.\
이때 input texture에 대한 GPU 작업이 끝난 뒤에야 mipmap을 제대로 생성할 수 있다는 점에 주의하자.\
Trilinear filtering을 하지 않으면 aliasing과 같은 visual artifact가 나타날 수 있다.

#### 선택 사항 — Weighted arithmetic mean을 이용해 texel 건너뛰기

Blur fragment shader는 보통 input texture의 모든 texel을 fetch한다.\
Blur rendering의 interface를 좀 더 직관적으로 만들기 위해 'radius'를 pixel 단위로 정의할 수 있다.\
그리고 모든 texel을 fetch함으로써 blur 효과의 품질을 보장한다.\
그런데 성능을 높이기 위해 weighted arithmetic mean을 이용해 일부 texel을 건너뛸 수도 있다.\
Aliasing이 생길 수 있지만 반복 횟수를 절반으로 줄일 수 있다.

#### 화면 가장자리의 visual artifact 처리

화면 가장자리의 fragment에서는 texel이 부족해 visual artifact가 나타날 수 있다. 일반적인 경우에는 MIRRORED_REPEAT가 해결책이 될 수 있다.

## 결론 — 성능과 품질의 trade-off

성능과 품질 사이의 이 trade-off를 이해하지 못하면 만족스러운 해결책을 얻기 어려울 것이다.
