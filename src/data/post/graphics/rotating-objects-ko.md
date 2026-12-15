---
publishDate: 2019-04-28T13:32:20+03:00
title: 'Rotating objects in 3D Engines'
excerpt: 'Mouse drag로 object를 회전시키는 경우와 camera에 orbital rotation을 적용하는 경우를 비교한다.'
author: 'Woohyun Kim'
category: 'Graphics'
tags:
  - 'Unity'
  - 'Unreal'
  - 'Rotation'
  - 'Mathematics'
language: ko
translatedFrom: en
translations:
  ko: 'rotating-objects-ko'
  en: 'rotating-objects'
---

3D Engine을 쓰다 보면 object를 회전시킬 일이 많다. 여러 가지 방법이 있겠지만 여기서는 그중 몇 가지를 수식과 함께 살펴보자.

## 1. Mouse drag로 object 회전시키기

화면에서 mouse를 drag해 3D 공간의 object를 회전시키려 한다. 이때 알 수 있는 것은 mouse를 누른 위치와 현재 drag 중인 위치다. 우선 camera의 transform matrix는 고정해 두자.

<img src="/assets/projects/rotating-objects/rotating-objects.png" alt="화면상의 box를 왼쪽 아래에서 오른쪽 위로 drag하는 모습" width="634" height="361" />

왼쪽 원은 mouse를 누른 위치이고, 오른쪽 원은 현재 frame에서의 위치다. 그림과 같이 drag했다면 box를 오른쪽 위로, drag한 길이만큼 회전시키려는 뜻일 것이다.

그러려면 화면 위의 두 점으로부터 3D 공간에서의 회전각과 회전축을 구해야 한다.

### 회전각과 회전축

화면에서 $P=(x,y)$를 누르고 $P'=(x',y')$까지 drag했다고 하자. Mouse가 이동한 방향과 거리는 다음 vector로 알 수 있다.

$$
M = P' - P
$$

두 점이 서로 다를 때, $M$의 길이를 회전각으로 사용하자. 회전축은 어떻게 구하면 될까?

Camera가 $(0,0,a)$에서 원점을 바라보고 있다고 하자. 단, $a>0$이다. Camera의 LookAt 방향은 $(0,0,-a)$이다. 화면과 나란한 평면 위에서의 이동이므로 $M$의 세 번째 성분을 0으로 두자. 그러면 LookAt 방향과 이 vector의 cross product가 회전축이 된다.

<img src="/assets/projects/rotating-objects/rotating-objects-cross.png" alt="화면과 world 좌표계, 주황색으로 그린 drag 방향과 그에 수직인 회색 회전축" width="622" height="490" />

이제 회전각과 회전축을 모두 구했으니 이 둘로 quaternion을 만들어 object를 회전시키면 된다. 아래 예제에서는 Canvas의 $+y$ 방향이 아래쪽이므로 `dy`의 부호를 바꿨다.

```java
@Override
public void onDown(MouseEvent e, Object o) {
    // Save the orientation at mouse-down.
    prevOrientation = o.get().getTransformData().getOrientation();
    prevX = e.x;
    prevY = e.y;
}

// Canvas coordinates increase to the right and down.
@Override
public void onDrag(MouseEvent e, Object o) {
    // Compute P' - P, then flip the y component.
    int dx = e.x - prevX;
    int dy = e.y - prevY;
    Vector3f delta = new Vector3f(dx, -dy, 0);

    // Angle
    float angle = delta.length();

    // (0, 0, -1) is the camera's viewing direction.
    Vector3f rotAxis = new Vector3f(0, 0, -1).cross(delta).normalize();

    // Apply a local rotation to the saved orientation.
    Quaternionf rotation = new Quaternionf(new AxisAngle4f(angle, rotAxis));
    Quaternionf newOrientation = new Quaternionf(prevOrientation).mul(rotation);

    // For a world-space rotation, use rotation * prevOrientation.
    o.get().getTransformData().setOrientation(newOrientation);
}
```

그런데 위 코드처럼 object의 local 좌표계를 기준으로 회전시켜 보면, 어느 한 축을 기준으로 180도 이상 회전했을 때부터 원하는 방향으로 회전시키기가 조금 어려워진다. Object는 뒤집혔는데 화면을 바라보는 camera는 그대로이기 때문이다.

이런 식의 local rotation은 FPS 게임에서처럼 1인칭 시점의 camera를 회전시킬 때 쓰기 좋다. 여기서는 3인칭 시점처럼 object를 밖에서 보고 있다. 그러면 이번에는 camera를 움직여 보자.

## 2. Camera의 orbital rotation

Mouse를 drag할 때마다 camera의 view matrix를 바꿔도 화면에 보이는 object의 모습이 달라진다. Google Earth에서 지구를 이리저리 살펴볼 때를 생각해 보자. Camera가 object를 중심으로 한 sphere 위에서 움직이면서 계속 그 중심을 바라보는 것과 같다.

Camera의 local 좌표계를 기준으로 회전시키려면 먼저 camera의 orthogonal basis를 구해야 한다.

### Camera의 orthogonal basis

Camera의 위치가 주어지면 보통 up vector와 바라볼 위치를 지정해 LookAt을 설정한다.

<img src="/assets/projects/rotating-objects/camera-lookat.png" alt="Camera의 up vector와 object를 향하는 LookAt 방향" width="398" height="417" />

빨간색 화살표인 up vector는 화면의 위쪽을, LookAt vector는 화면 중앙에 무엇이 보일지를 나타낸다.

두 방향이 서로 수직이라고 가정하고, 각각의 단위 vector를 $U$, $L$이라 하자. Camera의 orthogonal basis $O$는 다음과 같다.

$$
\begin{aligned}
O.z &= -L \\
O.y &= U \\
O.x &= \operatorname{cross}(L,U)
\end{aligned}
$$

Mouse를 오른쪽으로 drag했을 때 ‘오른쪽’은 camera에서 본 방향이다. 따라서 화면에서의 이동량을 world 좌표로 옮길 때도 이 basis를 사용해야 한다. 아래 코드의 `prevCameraBasis[0]`과 `prevCameraBasis[1]`이 각각 $O.x$, $O.y$다.

### Camera에 회전 적용하기

이제 앞에서와 마찬가지로 drag한 방향과 거리로 회전축과 회전각을 구해 camera에 적용해 보자.

<img src="/assets/projects/rotating-objects/camera-orbital-rotation.png" alt="Object를 중심으로 camera의 위치와 up vector가 함께 회전하는 모습" width="594" height="394" />

그림과 같이 camera의 위치와 up vector를 함께 회전시킨다. 바라볼 위치는 그대로 두었으므로 camera의 위치가 바뀌면 LookAt 방향도 바뀐다. 여기서는 회전 중심을 원점으로 두었다.

```java
@Override
public void onDown(MouseEvent e, TransformCamera camera) {
    // Save the camera basis and transform at mouse-down.
    prevCameraBasis = camera.getOrthonormalBasisOrientationBase();
    prevCameraTransform = camera.getTransformData().getCurrentTransformMatrix();
    prevPosition = camera.getTransformData().getPosition3f();
    prevX = e.x;
    prevY = e.y;
}

@Override
public void onDrag(MouseEvent e, TransformCamera camera) {
    Point delta = new Point(e.x - prevX, -(e.y - prevY));

    // Express the drag in world space using the camera basis.
    Vector3f dx = new Vector3f(prevCameraBasis[0]).mul(delta.x);
    Vector3f dy = new Vector3f(prevCameraBasis[1]).mul(delta.y);
    Vector3f direction = new Vector3f(dx).add(dy);

    // Find the rotation angle and axis as before.
    float angle = direction.length();
    Vector3f rotAxis = new Vector3f(direction).cross(prevPosition).normalize();
    Quaternionf rotation = new Quaternionf(new AxisAngle4f(angle, rotAxis)).normalize();

    // Rotate the camera about the origin.
    Matrix4f transform = TransformData.getOrbitalRotationLookup(prevCameraTransform, zero, rotation);
    camera.setTransformData(transform);
}

// TransformData#getOrbitalRotationLookup
public static Matrix4f getOrbitalRotationLookup(Matrix4f xForm, Vector3f center, Quaternionf rotation) {
    // Get the position and up vector from the camera transform.
    TransformData data = new TransformData(xForm);
    Vector3f newPosition = data.getPosition3f();
    Vector4f up = new Vector4f();
    data.getCurrentTransformMatrix().getColumn(1, up);
    Vector3f newUpVector = new Vector3f(up.x, up.y, up.z);

    // Rotate the camera position and up vector.
    newPosition = rotation.transform(newPosition.sub(center));
    newUpVector = rotation.transform(newUpVector);

    // Keep the camera pointed at the center.
    Matrix4f ret = new Matrix4f();
    ret.setLookAt(newPosition, center, newUpVector);
    ret.invert(); // From view matrix to camera transform
    return ret;
}
```

이제 첫 번째 방법으로 돌아가 보자. Camera가 이렇게 움직인 뒤에도 처음처럼 object를 회전시킬 수 있을까?

## 3. Camera가 움직일 때의 object 회전

첫 번째 방법에서는 camera를 $z$축 위에 고정했다. 화면의 가로, 세로 방향이 world 좌표계(WCS)의 $x$, $y$축과 일치했으므로 화면에서 구한 회전축을 그대로 쓸 수 있었다.

Camera가 움직이면 화면의 기준이 되는 camera 좌표계(CCS)와 WCS의 방향이 달라진다. 이때는 같은 방향으로 drag해도 회전축을 camera의 방향에 맞춰 변환해야 한다.

먼저 object의 orientation을 $o$, 회전시킨 결과를 $R$이라 하자. 회전의 기준에 따라 matrix를 곱하는 순서가 달라진다.

1. WCS 기준의 회전 $x_w$를 적용하면 $R = x_w \cdot o$.
2. Local 좌표계(LCS) 기준의 회전 $x_l$을 적용하면 $R = o \cdot x_l$.

이번에는 $o$ 자리에 camera의 view matrix $v$를 놓고, 첫 번째 방법으로 구한 회전 $x_w$를 왼쪽에 곱해 보자. 오른쪽에 어떤 회전 $x_l$을 곱해야 같은 결과를 얻을 수 있을까?

$$
R = x_w \cdot v = v \cdot x_l
$$

양변의 왼쪽에 $v^{-1}$을 곱하면 다음과 같다.

$$
x_l = v^{-1} \cdot x_w \cdot v
$$

여기서는 camera가 기준이므로 이 회전을 $x_v$라 하자.

$$
x_v = v^{-1} \cdot x_w \cdot v
$$

이제 첫 번째 식의 $x_w$ 자리에 $x_v$를 넣어 $R = x_v \cdot o$로 회전시키면 된다. 필요에 따라 local rotation을 적용해도 된다. 아래 코드에서는 회전시킬 object로 cube map을 사용했다.

```java
// Rotate a cube map with the same drag gesture as in the first example.
@Override
public void onDown(MouseEvent e, GLPreview preview) {
    prevOrientation = TypeConverter.FloatArrayToQuaternionf(preview.getCubemap());
    prevX = e.x;
    prevY = e.y;
}

@Override
public void onDrag(MouseEvent e, GLPreview preview) {
    int dx = e.x - prevX;
    int dy = e.y - prevY;
    Vector3f delta = new Vector3f(dx, -dy, 0);

    float angle = delta.length() / CAM_SENSITIVITY;
    Vector3f rotAxis = new Vector3f(0, 0, -1).cross(delta).normalize();
    Matrix4f rotationMat = new Matrix4f().set(new AxisAngle4f(angle, rotAxis));

    // Convert the drag rotation using the view matrix.
    Matrix4f viewMatrix = new Matrix4f().set(mCamera.getViewMatrix());
    Matrix4f viewMatrixInv = new Matrix4f(viewMatrix).invert();
    rotationMat = viewMatrixInv.mul(rotationMat).mul(viewMatrix); // x_v
    Quaternionf rotationCameraBased = new Quaternionf();
    rotationMat.getUnnormalizedRotation(rotationCameraBased);

    Quaternionf newOrientation = rotationCameraBased.mul(new Quaternionf(prevOrientation)); // x_v * o
    mPreviewCanvas.setCubemap(TypeConverter.quaternionfToFloatArray(newOrientation));
    if(!mPreviewCanvas.isDisposed()) {
        mPreviewCanvas.redraw();
    }
}
```

이렇게 하면 camera가 어느 위치에 있더라도 orbital rotation을 할 때처럼 mouse drag로 object를 자유롭게 회전시킬 수 있다.
