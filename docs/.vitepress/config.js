import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'RMath',
  description: 'Drop-in numerical accelerator for Python, powered by Rust.',

  // Served from https://ay-developerweb.github.io/rmath/ (a project page), so every
  // asset and link must be prefixed with /rmath/.  Without this the site loads
  // unstyled because /assets/... resolves to the account root and 404s.
  base: '/rmath/',

  head: [
    // head hrefs are not rewritten by `base`, so the prefix is spelled out here.
    ['link', { rel: 'icon', type: 'image/svg+xml', href: '/rmath/logo.svg' }],
  ],

  themeConfig: {
    logo: '/logo.svg',
    siteTitle: 'rmath',

    nav: [
      { text: 'Home', link: '/' },
      { text: 'Install', link: '/install' },
      { text: 'Quickstart', link: '/quickstart' },
      { text: 'Benchmarks', link: '/benchmarks' },
      { text: 'Matrix benchmarks', link: '/benchmarks-matrix' },
      { text: 'Element-wise benchmarks', link: '/benchmarks-scaling' },
      {
        text: 'API',
        items: [
          { text: 'array', link: '/api/array' },
          { text: 'Array', link: '/api/array-class' },
          { text: 'Tensor (class)', link: '/api/tensor' },
          { text: 'RNG / Generators', link: '/api/rng' },
          { text: 'vector', link: '/api/vector' },
          { text: 'Vector (class)', link: '/api/vector-class' },
          { text: 'VectorInt (class)', link: '/api/vector-int' },
          { text: 'rmath (top level)', link: '/api/rmath' },
          { text: 'nn', link: '/api/nn' },
          { text: 'stats', link: '/api/stats' },
          { text: 'Distributions', link: '/api/stats-distributions' },
          { text: 'linalg', link: '/api/linalg' },
          { text: 'scalar (module)', link: '/api/scalar' },
          { text: 'Scalar (class)', link: '/api/scalar-class' },
          { text: 'Complex (class)', link: '/api/scalar-complex' },
          { text: 'LazyPipeline', link: '/api/scalar-pipeline' },
          { text: 'calculus', link: '/api/calculus' },
          { text: 'constants', link: '/api/constants' },
          { text: 'geometry', link: '/api/geometry' },
          { text: 'signal', link: '/api/signal' },
          { text: 'special', link: '/api/special' },
        ],
      },
      {
        text: 'Dev',
        items: [
          { text: 'Architecture', link: '/dev/architecture' },
          { text: 'Setup', link: '/dev/setup' },
          { text: 'Testing', link: '/dev/testing' },
          { text: 'Type Contract', link: '/dev/type_contract' },
        ],
      },
    ],

    sidebar: [
      {
        text: 'Getting Started',
        items: [
          { text: 'Install', link: '/install' },
          { text: 'Quickstart', link: '/quickstart' },
          { text: 'Benchmarks', link: '/benchmarks' },
          { text: 'Matrix benchmarks', link: '/benchmarks-matrix' },
          { text: 'Element-wise benchmarks', link: '/benchmarks-scaling' },
        ],
      },
      {
        text: 'API Reference',
        items: [
          {
            text: 'array',
            collapsed: false,
            items: [
              { text: 'array (module)', link: '/api/array' },
              { text: 'Array (class)', link: '/api/array-class' },
              { text: 'Tensor (class)', link: '/api/tensor' },
            ],
          },
          { text: 'RNG / Generators', link: '/api/rng' },
          {
            text: 'vector',
            collapsed: false,
            items: [
              { text: 'vector (module)', link: '/api/vector' },
              { text: 'Vector (class)', link: '/api/vector-class' },
              { text: 'VectorInt (class)', link: '/api/vector-int' },
            ],
          },
           { text: 'rmath (top level)', link: '/api/rmath' },
          { text: 'nn', link: '/api/nn' },
          {
            text: 'stats',
            collapsed: false,
            items: [
              { text: 'stats (module)', link: '/api/stats' },
              { text: 'Distributions', link: '/api/stats-distributions' },
            ],
          },
          { text: 'linalg', link: '/api/linalg' },
          {
            text: 'scalar',
            collapsed: false,
            items: [
              { text: 'scalar (module)', link: '/api/scalar' },
              { text: 'Scalar (class)', link: '/api/scalar-class' },
              { text: 'Complex (class)', link: '/api/scalar-complex' },
              { text: 'LazyPipeline', link: '/api/scalar-pipeline' },
            ],
          },
          { text: 'calculus', link: '/api/calculus' },
          { text: 'constants', link: '/api/constants' },
          { text: 'geometry', link: '/api/geometry' },
          { text: 'signal', link: '/api/signal' },
          { text: 'special', link: '/api/special' },
        ],
      },
      {
        text: 'Development',
        items: [
          { text: 'Architecture', link: '/dev/architecture' },
          { text: 'Setup', link: '/dev/setup' },
          { text: 'Testing', link: '/dev/testing' },
          { text: 'Type Contract', link: '/dev/type_contract' },
        ],
      },
    ],

    socialLinks: [
      { icon: 'github', link: 'https://github.com/Ay-developerweb/rmath' },
    ],

    footer: {
      message: 'Released under the MIT License.',
      copyright: 'Copyright 2026 Ayomide Adediran',
    },

    search: {
      provider: 'local',
    },

    editLink: {
      pattern: 'https://github.com/Ay-developerweb/rmath/edit/main/docs/:path',
      text: 'Edit this page on GitHub',
    },
  },
})
