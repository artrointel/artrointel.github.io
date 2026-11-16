# Artrointel Portfolio

김우현의 개인 포트폴리오입니다. 이력서, 프로젝트, 기술 블로그를 한국어와 영어로 제공합니다. Astro와 Tailwind CSS로 구성하며 GitHub Pages에 정적 사이트를 배포합니다.

## 로컬 실행

Node.js 지원 범위는 `package.json`의 `engines`를 참고합니다.

```powershell
npm.cmd ci
npm.cmd run dev:debug
```

`http://localhost:4321/ko` 또는 `/en`에서 확인합니다. 위 명령은 Windows PowerShell 기준이며, 다른 셸에서는 `npm.cmd` 대신 `npm`을 사용합니다.

## 주요 경로

| 경로                            | 역할                                                        |
| ------------------------------- | ----------------------------------------------------------- |
| `src/pages`                     | 한국어·영어 페이지와 블로그 라우트                          |
| `src/data/post`                 | 주제별 하위 폴더로 관리하는 Markdown·MDX 블로그 원고        |
| `src/components/blog`           | 목차, 섹션, 코드 펼침, 시리즈, 카드, 페이지 이동 등 공통 UI |
| `src/assets`, `public/assets`   | 사이트에서 사용하는 이미지·동영상·정적 자산                 |
| `src/utils/blog.ts`             | 원고 조회, 시리즈 구성, 언어 선택, 페이지 분할              |
| `src/data/post-series.ts`       | 파일을 수정하지 않고 보존할 원문의 시리즈 소속              |
| `templates/blog`                | 새 글·시리즈를 위한 작성 템플릿과 사용 안내                 |
| `docs`                          | 프로젝트 계획과 리뷰 기록                                   |
| `tmp`                           | 이전 사이트의 원고와 개인 프로젝트 원본 자료                |
| `vendor`                        | 현재 사용하는 AstroWind 설정·타입·빌드 통합                 |
| `.github/workflows/deploy.yaml` | GitHub Pages 빌드·배포                                      |

`tmp`와 `docs`, `templates`는 배포 파일에 포함되지 않습니다. 공개 저장소에서는 원본 파일을 열어볼 수 있습니다.

## 블로그 작성

[블로그 템플릿 안내](templates/blog/README.md)를 참고합니다. `article.mdx` 또는 `series-root.mdx`를 `src/data/post/<주제>/`로 복사해 작성할 수 있습니다. 폴더 경로는 공개 URL에 포함되지 않으며, 파일명은 전체 원고에서 유일해야 합니다.

- `draft: true`인 원고는 개발 서버에서 확인할 수 있고 프로덕션 빌드에서는 제외됩니다.
- 한·영 번역본이 모두 있으면 목록에는 선택 언어의 글만 표시합니다. 한 언어만 있으면 양쪽 목록에서 제공합니다.
- 시리즈는 대표 글 하나와 카드 내부의 하위 링크로 표시합니다.
- 페이지당 최대 5개 항목을 표시합니다.
- 언어 전환은 헤더의 EN/KO를 사용합니다.
- Mali GPU 기존 세 편은 원문 보존 대상이므로 자동 포맷이나 일괄 수정을 하지 않습니다.

## 빌드와 검사

```powershell
npm.cmd run build
npm.cmd run check
```

빌드 결과는 `dist`에 생성됩니다. 전체 포맷 검사에는 기존 파일의 형식 차이가 남아 있으며, Mali GPU 원문과 `tmp` 아카이브는 보존 대상입니다. 언어별 목록 선택 테스트는 TypeScript 파일을 직접 실행할 수 있는 Node.js 환경에서 실행합니다.

```powershell
node --test tests/post-languages.test.ts
```

## 배포와 설정

`main` 브랜치에 push하면 GitHub Actions가 `npm ci`와 빌드를 수행하고 `dist`를 GitHub Pages에 배포합니다. 로컬 작업만으로는 배포되지 않습니다.

사이트 정보·SEO·블로그 설정은 `src/config.yaml`, 내비게이션은 `src/navigation.ts`, 빌드 설정은 `astro.config.ts`에서 관리합니다.

## 기반 템플릿과 라이선스

이 사이트는 AstroWind를 기반으로 구성했습니다. 현재 사용하는 런타임 통합은 `vendor`에, 원본 MIT 라이선스와 저작권 표시는 [LICENSE.md](LICENSE.md)에 보존합니다.
