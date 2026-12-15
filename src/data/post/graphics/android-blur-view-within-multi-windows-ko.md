---
publishDate: 2020-03-03T13:32:20+03:00
title: 'Android View blur with windows'
excerpt: 'Android P에서 다른 Window의 화면을 흐리게 처리해 View의 배경으로 쓰려면 어떻게 해야 할까?'
author: 'Woohyun Kim'
category: 'Android'
tags:
  - 'Android'
  - 'View'
  - 'Gaussian'
  - 'Blur'
  - 'Window'
  - 'Runtime'
language: ko
translatedFrom: en
translations:
  ko: 'android-blur-view-within-multi-windows-ko'
  en: 'android-blur-view-within-multi-windows'
---

Windows나 iOS, Ubuntu에서는 아래와 같은 blur 효과를 흔히 볼 수 있다. Android P에서는 이런 효과를 보기 어려웠다.

|                                       Windows                                       |                                   iOS                                    |                                      Ubuntu                                       |
| :---------------------------------------------------------------------------------: | :----------------------------------------------------------------------: | :-------------------------------------------------------------------------------: |
| [![Windows 10의 blur 효과](/assets/img/blur-win10.png)](/assets/img/blur-win10.png) | [![iOS의 blur 효과](/assets/img/blur-ios.png)](/assets/img/blur-ios.png) | [![Ubuntu의 blur 효과](/assets/img/blur-ubuntu.png)](/assets/img/blur-ubuntu.png) |

Blur를 적용하면 보기에는 좋지만, 화면의 내용을 알아보기 어려워질 때도 있다. 그래서 blur radius나 blend 방식, 배경을 어둡게 하는 데 쓰는 dim color와 dim level을 적절히 조절해야 한다.

화면을 그리는 방식은 조금씩 달라도 이들 OS는 모두 Window와 View를 사용한다.

## Window와 View

### 서로 독립적인 Window

화면에는 여러 Window가 겹쳐 있다. 이들을 순서대로 합성하는 일은 시스템의 compositor가 맡는다.

각 Window를 그리는 process가 서로 다를 수 있고, 한 process가 다른 process의 화면을 마음대로 읽을 수도 없다. 예를 들어 은행 앱의 화면을 아무 process에서나 캡처할 수 있어서는 안 될 것이다.

### 한 Window 안의 View

하나의 Window 안에는 여러 View가 계층 구조를 이룬다. 해당 process의 render thread가 이 View들을 하나의 buffer에 그리면, 그 결과가 Window의 내용이 된다.

따라서 각 Window는 다른 Window의 View hierarchy를 알 필요가 없다.

## iOS에서 버튼 뒤의 배경은 어떻게 그릴까?

아래 두 화면에서 버튼의 배경을 살펴보자.

|                                           iOS 배경화면 설정                                            |                                                        Safari                                                        |
| :----------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------------------------: |
| [![사진 위에 표시된 배경화면 설정 메뉴](/assets/img/blur-ios-view.png)](/assets/img/blur-ios-view.png) | [![웹 페이지 위에 표시된 Request Desktop Site 버튼](/assets/img/blur-ios-view2.png)](/assets/img/blur-ios-view2.png) |

버튼이 있는 Window와 그 뒤에 보이는 Window를 서로 다른 process가 그린다고 가정하자. 앞의 설명대로라면 버튼을 그리는 쪽은 뒤에 있는 Window의 내용을 알 수 없다. 그런데 버튼 바로 뒤에 해당하는 부분만 흐리게 보인다.

어떻게 하면 이런 효과를 낼 수 있을까?

## Android의 rendering 구조

Android에서도 한 Window 안의 View들을 그리는 일은 앱 쪽에서 처리한다. 이때 사용하는 것이 `RenderThread`다. 각 Window의 화면을 모아 합성하는 일은 `SurfaceFlinger`가 VSync에 맞춰 처리한다.

<img src="/assets/img/android-graphics-pipeline.png" alt="각 process의 BufferQueue와 SurfaceFlinger, Hardware Composer를 거쳐 화면이 표시되는 과정" width="601" height="334" />

각 process는 View들을 그린 결과를 Surface를 통해 SurfaceFlinger에 넘긴다. SurfaceFlinger는 Window가 쌓인 순서에 따라 화면을 합성하고, 최종 결과는 display driver로 전달된다.

## 배경 Window를 View에 반영하기

특정 Window 안에서는 뒤에 있는 Window의 화면을 직접 얻을 수 없다. 반면 compositor는 Window를 z-order에 따라 합성하므로, 이 과정에서 뒤쪽 Window들에 blur를 적용할 수 있다.

그러려면 compositor에서 blur 연산을 처리할 수 있어야 한다. Android의 composition engine은 완전히 추상화되어 있지는 않지만 여기에 blur 기능을 추가할 수 있다.

### Blur 처리한 buffer 공유하기

View의 배경에 blur가 필요할 때 앱이 compositor에 “내 Window 뒤에 있는 화면을 흐리게 그려 달라”고 요청한다고 하자.

Compositor는 화면을 합성하는 시점에 뒤쪽 Window들에 blur를 적용한다. 이제 그 결과를 요청한 process에 넘겨야 한다.

이때 buffer를 복사하지 않고 공유하면, 앱은 file descriptor를 통해 해당 buffer에 접근할 수 있다. `RenderThread`에서는 이를 View의 배경 texture로 사용하면 된다.

## 한 frame만큼의 지연

여기서 한 가지 생각해 보자. 앱이 요청한 결과를 **언제부터 사용할 수 있을까?**

<img src="/assets/img/android-graphics-pipeline-n-1.png" alt="앱이 56번째 frame에서 요청한 blur 결과를 57번째 frame에서 받아 사용하는 순서" width="625" height="290" />

앱이 $N-1$번째 frame을 그리면서 blur를 요청하면 SurfaceFlinger가 그 frame을 합성할 때 blur를 처리한다. 앱이 결과를 받아서 그릴 수 있는 시점은 다음 draw call, 즉 $N$번째 frame이다. 위 그림에서는 56번째 frame에 요청한 결과를 57번째 frame에서 사용한다.

나는 이 정도의 지연은 괜찮다고 생각한다. 연속된 두 frame에서 이미 흐려진 배경의 차이를 구분하기도 어렵고, 한 frame의 지연 자체도 대부분의 사용자가 알아차리기 어렵기 때문이다.

다른 OS에서도 같은 현상을 볼 수 있다. Windows 10에서 알림 센터를 열고 닫는 중에 `Print Screen` 키로 화면을 캡처해 보자.

---

Android P에서 이 방식을 구현했을 때도 다른 OS와 비슷한 결과를 얻었다. 다만 blur 연산이 추가되면서 전력 소모가 늘었다.

결국 전력 소모와 시각 효과 사이의 trade-off를 고려해야 한다.
