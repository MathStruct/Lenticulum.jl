// What is particular to the Lenticulum theory vault; everything the MathStruct sites share is in
// the engine (https://github.com/MathStruct/Icosahedrite, whose engine/src/lib/site.ts documents the
// options).
//
// docs/site/build.sh stages the vault and builds it with this file; see docs/site/README.md.
// Deployed as the front page of the site (docs/site/deploy_vault.sh); the API
// documentation (docs/src) and the tutorials are under api/dev/ (docs/site/stage_api.py).
export default {
  pageTitle: "Lenticulum — theory vault",
  pageTitleSuffix: " · Lenticulum",
  locale: "en-GB",
  // offered at the upper right of every note; <note>.zh.md or <note>.de.md beside a note is its
  // translation, and a note without one is shown in English
  languages: ["en", "de", "zh"],
  // A preview build (docs/make.jl off `master`) replaces this with …/preview. The custom
  // domain, not mathstruct.github.io: that redirects here, and giscus loads its theme
  // stylesheet from this URL, which a redirect (without a CORS header) would block.
  baseUrl: process.env.VAULT_BASEURL || "mathstruct.org/Lenticulum.jl",
  // Prompts/ holds the authoring prompts, not vault content
  ignorePatterns: ["templates", "Prompts"],
  // build.sh sets each staged file's date from git (git_dates.py), so the filesystem date is
  // the source's last change
  dateSources: ["frontmatter", "filesystem"],
  // `combine` in a note leads to its docstring and source line, or to a list if several functions
  // or Lean definitions have the name. A name that should stay as it is goes into `plain: ["…"]`.
  code: {
    repo: "https://github.com/MathStruct/Lenticulum.jl",
    dir: "../..",
    sources: ["lib/*/src/**/*.jl", "lib/*/ext/**/*.jl", "lean/**/*.lean"],
    // a page for each Lean file, with its text and all its declarations
    leanFiles: true,
  },
  // the works cited in the API documentation and the tutorials
  bibliography: ["../src/refs.bib"],
  // ```@example name``` in docs/src: run by the build, results in .example-cache/ (committed)
  examples: {
    julia: {
      command: ["julia", "--project=docs"],
      dir: "../..",
      depends: ["lib/VariationalDiffusion.jl/src/**/*.jl", "lib/VariationalDiffusion.jl/Project.toml"],
    },
  },
  rss: false,
  footerLinks: {
    "API documentation": `https://${process.env.VAULT_BASEURL || "mathstruct.org/Lenticulum.jl"}/api/dev/`,
    GitHub: "https://github.com/MathStruct/Lenticulum.jl",
  },
  // Every note has a giscus comment thread, stored as a GitHub Discussion in the repository's
  // "Announcements" category (only maintainers and the giscus app open threads there; anyone
  // signed in to GitHub can reply and react). A note opts out with `comments: false` in its
  // frontmatter.
  comments: {
    repo: "MathStruct/Lenticulum.jl",
    repoId: "R_kgDOUPo0Lw",
    category: "Announcements",
    categoryId: "DIC_kwDOUPo0L84DIUJp",
  },
  // no threads on a preview build (VAULT_COMMENTS=0, set by docs/make.jl off `master`)
  commentsEnabled: process.env.VAULT_COMMENTS !== "0",
}
