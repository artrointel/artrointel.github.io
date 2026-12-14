---
publishDate: 2020-03-03T13:32:20+03:00
title: "Android View blur with windows"
excerpt: "배경 window를 이용한 View의 blur 구현"
author: "Woohyun Kim"
category: "Android"
tags:
  - "Android"
  - "View"
  - "Gaussian"
  - "Blur"
  - "Window"
  - "Runtime"
language: ko
translations:
  ko: "android-blur-view-within-multi-windows-ko"
  en: "android-blur-view-within-multi-windows"
---

## 배경 window를 이용한 Blurred View

Android OS를 제외한 여러 platform에서 blur rendering을 볼 수 있다. MS Windows, Apple의 IOS, Ubuntu가 그 예이다.

| Windows | IOS | Ubuntu |
|:-------:|:---:|:------:|
| [![](/assets/img/blur-win10.png)](/assets/img/blur-win10.png) | [![](/assets/img/blur-ios.png)](/assets/img/blur-ios.png) | [![](/assets/img/blur-ubuntu.png)](/assets/img/blur-ubuntu.png) |

Blur rendering은 Graphics에서 아주 흔히 사용되며, platform의 look and feel을 좋게 한다. (*때로는 이 blur rendering 때문에 내용이 잘 보이지 않을 수도 있다.*)\
이러한 blur rendering에는 사용자 경험을 위해 시각 효과를 조절할 수 있는 blur radius, blend, dim color와 level 등의 parameter가 있다.

대부분의 platform은 어떤 식으로든 customized rendering을 지원하는 것 같다.\
이들 platform에는 공통적으로 'window'와 'view'로 구성된 display system이 있다.

#### 1. 서로 독립적인 여러 window를 표시하는 'Window' system

- 화면을 표시하기 위한 window stack이 있고, 'Composer'라는 system process가 이들을 순서대로 합성한다.
- 일반적으로 각 window는 별도의 process에서 처리된다. 즉, 각각 독립적인 보안 영역을 가진다는 의미이다.

예를 들어 은행 application의 window를 외부의 임의의 process에서 화면 캡처할 수 있어서는 안 된다.

#### 2. 하나의 window 안에서 계층 구조를 이루는 'View' system

각 process에서 rendering하는 window는 view hierarchy를 가질 수 있다. 이 view object들은 해당 process 내의 render thread가 rendering한다.\
Render thread가 hierarchy tree에 있는 모든 view를 하나의 buffer에 그리면 이것이 하나의 window가 된다.

이런 구조에서는 당연히 각 window가 서로의 'view' tree를 알 필요가 없다.

---

## IOS에서 배경 window를 이용한 View blur rendering

IOS의 예를 살펴보자.

| IOS Sample 1 | IOS Sample 2 |
|:-------:|:---:|
| [![](/assets/img/blur-ios-view.png)](/assets/img/blur-ios-view.png) | [![](/assets/img/blur-ios-view2.png)](/assets/img/blur-ios-view2.png) |

버튼 뒤에 배경 window들이 있다고 가정해 보자.\
Blur가 적용된 버튼을 표시하는 최상위 window는 배경 window들과 독립된 process에서 rendering할 것이다.\
그런데도 view의 배경에는 부분적으로 blur가 적용된 texture가 보인다.

그렇다면 어떻게 하는 것일까?

---

## Android OS의 Rendering system

Android OS에도 앞서 설명한 것과 비슷한 window와 view system이 있다.
Window process가 호출하는 'RenderThread'가 hierarchy 안의 모든 view를 그린다.
이 window들은 'vsync'라는 hardware 신호에 맞춰 window compositor인 'SurfaceFlinger' system process에서 한꺼번에 쌓이고 합성된다.

<img src="/assets/img/android-graphics-pipeline.png" />

즉, 각 process는 모든 view를 rendering하고 그 결과를 하나의 window(Surface)로 SurfaceFlinger에 전달한다.
SurfaceFlinger는 window stack을 합성해 화면을 구성한다.
이렇게 만들어진 최종 화면의 buffer는 display driver에 전달된다.

---

### View에 배경 window 투영하기

Window/view system의 제약으로 인해 특정 window 안에서는 배경의 rendering 결과를 얻을 수 없다.
이를 가능하게 하려면 compositor에서 window를 z-order에 따라 쌓고 합성하는 동안 blur rendering을 해야 한다.
즉, compositor가 blur rendering을 위해 'Abstract Composition engine'과 같은 것을 지원해야 한다는 뜻이다.

다행히 Android OS에는 완전한 abstract composition engine은 아니지만 composition engine이 있다.
따라서 blur를 지원하는 compositor를 만들 수 있다.

### Application process에서 compositor에 blur 처리한 texture buffer의 공유 요청

View의 배경에 blur를 적용하고 싶은 window process는 compositor에 “내 뒤에 있는 window들에 blur rendering을 해 달라”고 요청할 수 있다.
그러면 compositor는 이 요청을 받아 합성 시점에 뒤에 있는 window들을 engine으로 rendering한다.
이렇게 rendering한 buffer는 platform 차원에서 요청한 process에 zero-copy로 공유해야 한다.
Window process는 system 차원에서 blur 처리된 raw data의 file descriptor를 얻을 수 있게 된다.
마지막으로 RenderThread는 system에서 공유한 blur buffer를 배경 texture로 사용할 수 있다.

#### 제약 사항 — 1 frame latency

위와 같은 방식에서 frame 순서와 관련해 염두에 두어야 할 중요한 문제가 있다.

<img src="/assets/img/android-graphics-pipeline-n-1.png" />

N-1번째 frame을 rendering할 때 view에 blur 처리한 배경을 사용하겠다고 요청하면, compositor(SurfaceFlinger)도 N-1번째 frame에서 blur compositor engine으로 모든 window를 합성한다.
따라서 process가 다음 draw call에서 blur 처리된 'N-1 buffer'를 사용할 때는 실제로 N번째 frame을 rendering하고 있는 것이다.

나는 이 1 frame latency는 괜찮다고 생각한다. 대부분의 사용자가 알아차리기 매우 어렵기 때문이다.
연속된 두 frame에서 blur 처리한 texture의 차이를 알아보기 어려울 뿐만 아니라 1 frame의 지연 자체도 알아차리기 어렵다.

게다가 이 1 frame latency는 다른 platform에서도 볼 수 있다!
Windows 10에서도 이를 재현할 수 있다. Notification Center를 열고 닫으면서 'Print Screen' 키를 눌러 화면을 캡처해 보자.

---

내가 Android P OS에서 이 blur를 구현했을 때도 다른 platform과 같은 결과를 얻었다.
그리고 blur rendering 연산으로 인해 전력 소모가 증가했다.

따라서 전력 소모와 미적 효과 사이의 trade-off를 고려해야 한다.
