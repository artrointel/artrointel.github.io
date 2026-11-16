# 블로그 UI 템플릿

`article.mdx`는 일반 기술 글, `series-root.mdx`는 시리즈의 대표 글을 시작할 때 복사하는 템플릿입니다. 이 디렉터리는 블로그 콘텐츠 수집·배포 대상이 아닙니다.

## 새 글 작성

1. 템플릿을 `src/data/post/<주제>/<새-slug>.mdx`로 복사합니다.
2. 제목·요약·언어·본문과 목차를 작성합니다. `draft: true` 상태로 로컬에서 확인합니다.
3. 목차의 `#id`와 각 섹션의 `id`를 일치시킵니다.
4. 공개할 때 발행일·검색 노출 설정·draft 상태를 결정합니다.

원고는 `wff-xsd/`, `mali-gpu/`, `graphics/`, `machine-learning/`처럼 주제별 하위 폴더에 배치합니다. 새 주제가 생기면 폴더를 추가할 수 있습니다. 하위 폴더는 공개 URL에 포함되지 않으며, 파일명에서 확장자를 뺀 값이 글의 ID가 됩니다. 파일명은 전체 `post` 안에서 중복되지 않아야 합니다. 기존 파일명을 유지한 채 폴더를 옮기면 주소·번역·시리즈 연결은 유지됩니다.

## 공통 컴포넌트

| 컴포넌트            | 용도                                                       | 주요 속성                                        |
| ------------------- | ---------------------------------------------------------- | ------------------------------------------------ |
| `ArticleToc`        | 글 전체의 계층적 목차. 클릭하면 접힌 상위 섹션을 열고 이동 | `locale="ko"` 또는 `"en"`                        |
| `ArticleSection`    | 구분선이 있는 접힘 섹션                                    | `id`, `title`, `level={2 \| 3 \| 4}`, `open`     |
| `ArticleDisclosure` | 코드·예제·부연 설명의 접기/펼치기                          | `title`, `open`                                  |
| `SeriesToc`         | 시리즈 내 위치와 다른 편으로의 이동                        | `entries`, `locale`, `showDescriptions`, `label` |

`ArticleSection`의 기본 제목 단계는 h2이며 기본값은 펼침입니다. 하위 섹션은 `level={3}` 또는 `level={4}`로 구성합니다. 같은 부모 아래의 후속 섹션에는 구분선과 간격이 자동 적용됩니다. `ArticleDisclosure`도 기본 펼침이며, 초기 접힘이 필요하면 `open={false}`를 사용합니다.

`ArticleDisclosure`는 문서의 제목 계층을 추가하지 않습니다. 제목·목차에 들어갈 본문 단위는 `ArticleSection`, 코드나 보조 설명은 `ArticleDisclosure`로 작성합니다.

목차 내용은 Markdown 목록으로 작성하므로 글의 구조에 맞게 계층을 직접 정할 수 있습니다. 시리즈 목차는 다음 형식의 데이터를 받습니다.

```ts
[
  { href: '/ko/example-series', title: '시리즈 제목' },
  {
    href: '/ko/example-series-1',
    title: '1. 첫 번째 주제',
    description: '이 편에서 다루는 내용',
  },
];
```

`showDescriptions`를 지정하면 소개를 함께 표시합니다. 현재 페이지는 URL을 기준으로 자동 강조되며, 한국어·영어 및 기존의 언어 접두어 없는 글 주소에서도 동작합니다. `WffSeriesToc`는 WFF의 링크·소개 데이터를 공통 `SeriesToc`에 전달하는 얇은 래퍼입니다. 다른 시리즈에서는 `SeriesToc`를 직접 사용하면 됩니다.

## 시리즈 목록 구성

대표 글은 자신의 slug를 `series.root`로 지정하고 `order: 0`을 사용합니다. 하위 글은 같은 `root`와 읽는 순서에 해당하는 `order: 1`, `2`, …를 사용합니다.

```yaml
series:
  root: example-series
  order: 1
  title: '첫 번째 주제'
```

`series.title`은 대표 카드나 하위 링크에서 사용할 제목입니다. 페이지의 전체 제목은 기존 `title`에 작성합니다. 목록에서는 대표 글만 카드로 표시하고 하위 글은 카드 내부에 연결됩니다. 시리즈 본문 안의 이동 목록은 `SeriesToc`의 `entries`로 구성합니다.

원문 파일을 수정하지 않고 시리즈 소속만 추가해야 하는 보존 자료는 `src/data/post-series.ts`에서 별도로 연결할 수 있습니다.

## 영어판과 공통 페이지 기능

영어 원고에서는 `ArticleToc`, `SeriesToc`에 `locale="en"`을 지정하고 제목·목차·요약·본문도 영어로 작성합니다. 각 언어 원고의 `translations`에 서로 대응하는 slug를 등록하면 헤더의 언어 전환이 연결됩니다. 본문 안에는 별도 언어 전환 버튼을 넣지 않습니다.

```yaml
translations:
  ko: example-series-ko
  en: example-series
```

글의 제목·작성 정보·태그·언어 전환·공유·맨 위로 이동 버튼은 공통 글 레이아웃이 처리하므로 MDX에 복사하지 않습니다. 블로그 목록의 카드 전체 클릭·지원 언어 표시·페이지 넘김도 공통 기능입니다. 목록은 선택 언어의 번역본을 우선하며, 한 언어만 있는 글은 양쪽 목록에 표시합니다.

## 로컬 확인

```powershell
npm.cmd run dev:debug
```

`http://localhost:4321/ko/<새-slug>`에서 확인합니다. 목차 이동, 섹션 접힘, 모바일·다크 모드, 코드 가로 스크롤과 시리즈 링크를 검토합니다. `draft`는 프로덕션 페이지 생성을 제외하는 설정이며, 공개 저장소의 원본 파일을 비공개로 만들지는 않습니다.
