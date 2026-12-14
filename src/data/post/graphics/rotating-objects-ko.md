---
publishDate: 2019-04-28T13:32:20+03:00
title: "Rotating objects in 3D Engines"
excerpt: "3D Engine에서 object 회전시키기"
author: "Woohyun Kim"
category: "Graphics"
tags:
  - "Unity"
  - "Unreal"
  - "Rotation"
  - "Mathematics"
language: ko
translations:
  ko: "rotating-objects-ko"
  en: "rotating-objects"
---

## Rotating Objects

3D Engine을 사용하다 보면 object를 회전시킬 일이 많다. 수학적 정리를 바탕으로 몇 가지 회전 알고리즘을 설명과 함께 공유한다.\
물론 이 외에도 여러 가지 방법이 있을 수 있다.

---

### 1. 2D 화면에서 mouse drag로 3D 공간의 object 회전시키기

사용자가 화면에서 mouse drag로 object를 회전시키고자 한다고 가정하자.
즉, 화면에서 mouse를 눌렀을 때와 drag할 때의 두 위치를 가지고 object를 회전시켜야 한다. 편의상 camera의 transform matrix도 고정되어 있다고 가정하자.\
그러면 object와 mouse drag의 움직임은 아래 그림과 같을 것이다.

<img src="/assets/projects/rotating-objects/rotating-objects.png" />

왼쪽 원은 drag의 시작점(mouse를 눌렀을 때)이고, 오른쪽 원은 해당 frame에서 마지막으로 drag한 위치이다. 그러면 사용자는 box(object)를 오른쪽 위 방향으로 drag한 길이만큼 회전시키고자 했다고 볼 수 있다. 즉, display space의 두 점을 world space의 위치로 변환해야 한다.

**1) 화면에서 $P \rightarrow P'$로 drag할 때, $P=(x, y)$, $P'=(x', y')$로 정의하자.**\
그러면 각도의 크기는 MouseDirection $M = P' - P$의 scalar 값으로 정할 수 있다.

**2) Object를 보여 주는 고정된 camera의 위치를 $(0, 0, a > 0)$이라 가정하자.**\
그러면 아래 그림처럼 $M$과 camera의 'LookAt' 방향 vector $(0, 0, -a)$의 cross product로 회전축을 구할 수 있다.

<img src="/assets/projects/rotating-objects/rotating-objects-cross.png" />

이로써 각도와 회전축을 모두 구했다. 이 angle-axis로 rotation quaternion을 만들어 object를 회전시키자.

Source code는 다음과 같을 것이다.

```java
@Override
public void onDown(MouseEvent e, Object o) {
	// get previous orientation of the object on click-down.
	prevOrientation = o.get().getTransformData().getOrientation();
	// get mouse click-down position.
	prevX = e.x;
	prevY = e.y;
}
// Note: Canvas defines right direction as +x, down direction as +y.
@Override
public void onDrag(MouseEvent e, Object o) {
	// Calculate P' - P = (dx, dy) = delta
	int dx = e.x - prevX;
	int dy = e.y - prevY;
	Vector3f delta = new Vector3f(dx, -dy, 0);

	// Angle
	float angle = delta.length();

	// Axis: find axis of the rotation. (0, 0, -1) is just a position of fixed camera for this calculation.
	Vector3f rotAxis = new Vector3f(0, 0, -1).cross(delta).normalize();

	// Create and apply the rotation to previous object's orientation and set this orientation to the object.
	Quaternionf rotation = new Quaternionf(new AxisAngle4f(angle, rotAxis));
	Quaternionf newOrientation = new Quaternionf(prevOrientation).mul(rotation);

	// This newOrientation could be replaced by rotation * prevOrientation as needed.
	o.get().getTransformData().setOrientation(newOrientation);
}
```

이 방식은 잘 동작할 것이다. 그런데 위 코드처럼 local 기준으로 회전시켜 보면 어느 한 축의 회전 각도가 180도를 넘었을 때 object를 원하는 대로 회전시키기가 조금 어렵다는 것을 알 수 있다. Object가 뒤집혔기 때문이다. Camera의 view matrix가 고정되어 있으므로 뒤집힌 상태의 object를 회전시키는 것은 직관적이지 않을 것이다.

이처럼 local 기준으로 회전시키는 방법은 FPS 게임과 같은 1인칭 camera view에 쓰인다. 그런데 우리는 3인칭 camera view처럼 camera가 고정되어 있다고 가정했다. 그러니 다음 방법을 시도해 보자.

---

### 2. Mouse drag에 의한 camera의 orbital rotation

이번에는 object 대신 camera를 회전시켜 보자. Drag event가 발생할 때마다 화면에 보이는 object는 camera의 view matrix로도 변환할 수 있다. Drag한 뒤에 어떻게 되어야 할지 상상해 보자. 아마 사용자는 sphere 위에서 주위를 둘러보고 싶을 것이다. 실제로 Google Earth와 같다.

이를 위해 먼저 camera matrix의 orthogonal basis를 구해야 한다. Camera의 local coordinate system을 기준으로 camera의 orientation을 회전시킬 것이기 때문이다.
그러면 이 orthogonal basis를 기준으로 앞의 방법을 이용해 새로운 회전을 만들어 적용할 수 있다.

**1) Camera의 orthogonal basis**

일반적으로 camera의 LookAt은 아래와 같이 up vector와 look at position 두 가지 parameter로 정의한다.

<img src="/assets/projects/rotating-objects/camera-lookat.png" />

Up vector(빨간색 화살표)는 화면에서 위쪽 방향을 나타내고, look at vector는 camera가 화면 중앙에 무엇을 보여 주는지를 나타낸다.
이 정의에 따르면 up vector와 look at vector는 서로 수직일 수 있다. 따라서 이제 orthogonal basis를 구할 수 있다.

Camera의 orthogonal basis인 vector를 $O(x,y,z)$, up vector를 $U$, look at vector를 $L$이라 정의하자.\
그러면,

$$
\begin{aligned}
O.z &= -L \\
O.y &= U \\
O.x &= \operatorname{cross}(L, U)
\end{aligned}
$$

화면은 camera를 기준으로 표시되므로 mouse event의 모든 데이터를 camera view 기준의 데이터로 변환해야 한다. 다시 말해 이 orthogonal basis가 기준이 된다. \*(1)

**2) Camera에 회전 적용하기**

앞의 방법에서는 drag event에서 각도와 축을 이용해 회전을 구하는 방법을 알아보았다.
따라서 같은 방법으로 orthogonal basis를 기준으로 한 새로운 회전을 구할 수 있다. 이제 이 회전을 camera에 적용해 보자.

<img src="/assets/projects/rotating-objects/camera-orbital-rotation.png" />

위 그림을 보면 camera가 새로운 위치로 이동하면서 orientation이 바뀌고 up vector가 갱신되는 것을 알 수 있다.
LookAt vector도 갱신되는데, 이는 위치만 갱신해도 된다.

Source code는 다음과 같을 것이다.

```java
@Override
public void onDown(MouseEvent e, TransformCamera camera) {
	// get previous transform data of the camera on click-down
	// calculating normalized orthogonal basis.
	prevCameraBasis = camera.getOrthonormalBasisOrientationBase();
	prevCameraTransform = camera.getTransformData().getCurrentTransformMatrix();
	prevPosition = camera.getTransformData().getPosition3f();
	prevX = e.x;
	prevY = e.y;
}

@Override
public void onDrag(MouseEvent e, TransformCamera camera) {
	Point delta = new Point(e.x - prevX, -(e.y - prevY));

	// *(1) translate mouse data on screen to world space based on camera orthonormal basis.
	Vector3f dx = new Vector3f(prevCameraBasis[0]).mul(delta.x);
	Vector3f dy = new Vector3f(prevCameraBasis[1]).mul(delta.y);
	Vector3f direction = new Vector3f(dx).add(dy);

	// getting angle-axis for rotation same as previous solution.
	float angle = direction.length();
	Vector3f rotAxis = new Vector3f(direction).cross(prevPosition).normalize();
	Quaternionf rotation = new Quaternionf(new AxisAngle4f(angle, rotAxis)).normalize();

	// calculates new transform of the camera matrix by updating position and orientation.
	Matrix4f transform = TransformData.getOrbitalRotationLookup(prevCameraTransform, zero, rotation);
	camera.setTransformData(transform);
}

// TransformData#getOrbitalRotationLookup
public static Matrix4f getOrbitalRotationLookup(Matrix4f xForm, Vector3f center, Quaternionf rotation) {
	// gets up vector and position from the matrix.
	TransformData data = new TransformData(xForm);
	Vector3f newPosition = data.getPosition3f();
	Vector4f up = new Vector4f();
	data.getCurrentTransformMatrix().getColumn(1, up);
	Vector3f newUpVector = new Vector3f(up.x, up.y, up.z);

	// rotate camera position and up vector
	newPosition = rotation.transform(newPosition.sub(center));
	newUpVector = rotation.transform(newUpVector);

	// update look at vector.
	Matrix4f ret = new Matrix4f();
	ret.setLookAt(newPosition, center, newUpVector);
	ret.invert(); // to view matrix
	return ret;
}
```

마지막으로 첫 번째 방법으로 돌아가서 camera가 움직일 수 있는 경우의 회전을 생각해 보자.

---

### 3. 움직일 수 있는 camera의 view를 기준으로 object 회전시키기

고정된 camera view를 기준으로 object를 회전시키는 방법을 알아보았다. 그런데 camera view를 변환할 필요가 있다.
그래서 camera view가 바뀌더라도 object를 올바르게 회전시키는 방법을 알아보려 한다.

앞에서 mouse drag로부터 angle-axis로 구한 회전 데이터는 world coordinate system(WCS)에서의 회전 데이터였다. 그래서 camera의 위치를 $(0, 0, -a)$로 고정했던 것이다. 이 위치는 z축 위에 있으므로 WCS에서의 회전 데이터를 구할 수 있었다. 이제부터 화면에는 object가 WCS가 아닌 CCS를 기준으로 표시되므로 WCS에서의 회전 데이터를 CCS로 변환하려 한다.

다음을 다시 생각해 보자.

**1) WCS에서의 회전 $R = x_w * o$** 에서 $x_w$는 WCS에서 회전시키기 위한 rotation matrix이고 $o$는 회전시킬 object이다.

**2) WCS에서의 회전 $R = o * x_l$** 에서 $x_l$은 LCS에서 회전시키기 위한 rotation matrix이다.

$R = x_w * v$로 정의하자. 여기서 $R$은 회전의 결과 matrix이고 $v$는 camera matrix이다.
이는 $R$이 CCS를 기준으로 $x_w$만큼 회전한 결과라는 뜻이다. ($v$를 오른쪽에 곱했기 때문이다.)
물론 camera(view)를 local 회전 공식으로 회전시키면 $x_l$로도 같은 R 값을 얻을 수 있다.
위의 1)과 2)로부터 같은 R 값을 얻기 위한 $x_l$을 구할 수 있다.

$$
R = x_w * v = v * x_l
$$

따라서,

$$
x_l = v^{-1} * x_w * v
$$

이제 'local'이 'camera'이므로 $x_l$을 CCS에서의 회전을 나타내는 $x_v$로 표기할 수 있다.\
따라서 $x_v = v^{-1} * x_w * v$이다.

마지막으로 WCS에서의 회전 공식 $R = x_w * o$를 다시 사용한다.
(여기에서 LCS에서의 회전을 적용해도 된다.)

```java
// (SAME AS ABOVE SOLUTION 1.)
// Note that object for rotation is cube map in this code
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
	// Sets rotated orientation.
	float angle = delta.length() / CAM_SENSITIVITY;
	Vector3f rotAxis = new Vector3f(0, 0, -1).cross(delta).normalize();
	Matrix4f rotationMat = new Matrix4f().set(new AxisAngle4f(angle, rotAxis));

	/** ADDED SOLUTION HERE **/
	// Get x_v from x_w and view matrix.
	Matrix4f viewMatrix = new Matrix4f().set(mCamera.getViewMatrix());
	Matrix4f viewMatrixInv = new Matrix4f(viewMatrix).invert();
	rotationMat = viewMatrixInv.mul(rotationMat).mul(viewMatrix); // x_v
	Quaternionf rotationCameraBased = new Quaternionf();
	rotationMat.getUnnormalizedRotation(rotationCameraBased);
	/** ADDED SOLUTION HERE END **/

	Quaternionf newOrientation = rotationCameraBased.mul(new Quaternionf(prevOrientation)); // x_w * o
	mPreviewCanvas.setCubemap(TypeConverter.quaternionfToFloatArray(newOrientation));
	if(!mPreviewCanvas.isDisposed()) {
		mPreviewCanvas.redraw();
	}
}
```

Orbital rotation의 결과와 마찬가지로 어떤 camera에서도 mouse drag로 object를 자유롭게 회전시킬 수 있을 것이다.

---
