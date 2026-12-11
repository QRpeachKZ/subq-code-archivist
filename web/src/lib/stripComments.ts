// Browser comment stripper: a small state-machine lexer (NOT regex).
//
// It understands string literals, template literals (with ${} interpolation),
// character/rune literals, raw strings (Go backticks, Python r-prefix and
// triple quotes), Java text blocks, Rust raw strings (r"…" / r#"…"#),
// C++ raw strings (R"delim(…)delim"), JS regex literals, Rust nested block
// comments, Rust lifetime-vs-char disambiguation, and JSX text.
// Comment markers that appear inside any literal — or inside JSX text —
// are preserved verbatim: `//` inside "https://…" is never stripped.

export type CommentFamily =
  | 'slash'
  | 'hash'
  | 'php'
  | 'sql'
  | 'rust'
  | 'go'
  | 'java'
  | 'cpp'
  | 'html';

const FAMILIES = new Set<string>([
  'slash', 'hash', 'php', 'sql', 'rust', 'go', 'java', 'cpp', 'html',
]);

const JS_EXTS = new Set(['js', 'jsx', 'ts', 'tsx', 'mjs', 'cjs', 'vue', 'svelte']);
const JSX_EXTS = new Set(['tsx', 'jsx']);
const CPP_RAW_EXTS = new Set(['cpp', 'cc', 'cxx', 'hpp', 'hh']);

function extensionOfPath(path: string): string {
  const base = path.split('/').pop() ?? path;
  const idx = base.lastIndexOf('.');
  return idx <= 0 ? '' : base.slice(idx + 1).toLowerCase();
}

export function familyForPath(path: string): CommentFamily {
  switch (extensionOfPath(path)) {
    case 'py':
    case 'rb':
    case 'sh':
    case 'bash':
    case 'zsh':
    case 'pl':
    case 'pm':
    case 'r':
      return 'hash';
    case 'php':
      return 'php';
    case 'sql':
      return 'sql';
    case 'rs':
      return 'rust';
    case 'go':
      return 'go';
    case 'java':
      return 'java';
    case 'cpp':
    case 'cc':
    case 'cxx':
    case 'hpp':
    case 'hh':
    case 'c':
    case 'h':
      return 'cpp';
    case 'html':
    case 'htm':
      return 'html';
    default:
      return 'slash';
  }
}

type Mode =
  | 'code'
  | 'sq'
  | 'dq'
  | 'tpl'
  | 'raw'
  | 'regex'
  | 'line'
  | 'block'
  | 'textblock'
  | 'rawdelim'
  | 'htmlcomment';

const REGEX_ALLOWED_AFTER = new Set([
  '', '\n', '(', ',', '=', ':', '[', '!', '&', '|', '?', ';', '{', '}', '+', '-', '*', '%', '<', '>', '^', '~',
]);
const REGEX_ALLOWED_WORDS = new Set(['return', 'typeof', 'case', 'in', 'of', 'new', 'delete', 'void']);

export function stripComments(source: string, pathOrFamily = ''): string {
  const directFamily = FAMILIES.has(pathOrFamily) ? (pathOrFamily as CommentFamily) : null;
  const family: CommentFamily = directFamily ?? familyForPath(pathOrFamily);
  const ext = directFamily
    ? directFamily === 'slash'
      ? 'ts'
      : directFamily
    : extensionOfPath(pathOrFamily);

  const isJsLike = JS_EXTS.has(ext);
  const isJsx = JSX_EXTS.has(ext);
  const isJava = family === 'java';
  const isCppRaw = CPP_RAW_EXTS.has(ext);
  const isHtmlLike = ext === 'vue' || ext === 'svelte' || family === 'html';
  const isRuby = ext === 'rb';
  const isPythonLike = ext === 'py';
  const hashComments = family === 'hash' || family === 'php';
  const sqlLineComments = family === 'sql';
  const slashLineComments =
    family === 'slash' || family === 'php' || family === 'rust' ||
    family === 'go' || family === 'java' || family === 'cpp';
  const blockComments = slashLineComments || sqlLineComments; // SQL /* … */ too
  const nestedBlock = family === 'rust';

  let out = '';
  const n = source.length;
  let i = 0;
  let mode: Mode = 'code';
  let quote = '';
  let triple = false;
  let rawString = false;
  let rawTerminator = ''; // C++ )delim" / Rust "#…# terminator for 'rawdelim'
  let blockDepth = 0;
  let regexInClass = false;
  // Template-literal interpolation stack: brace depth inside each ${ … }.
  const interpStack: number[] = [];
  // JSX: inside element text (after a tag's closing '>'), inside a tag, and
  // the brace depth of { … } expression containers opened from JSX text.
  let jsxText = false;
  let jsxTagOpen = false;
  let jsxTagBraceDepth = 0;
  let jsxExprDepth = 0;
  // Per-element saved expression depths: an element nested inside a JSX
  // expression container (e.g. <li> inside {items.map(…)}) must not share
  // the container's depth, or its closing tag is lexed as code and lost.
  const jsxExprStack: number[] = [];
  // Open-element stack: JSX text only resumes inside a parent element, so
  // trailing code after </…> is lexed as code again.
  const jsxStack: string[] = [];
  let pendingJsxTag: { name: string; closing: boolean } | null = null;
  let prevSig = ''; // last significant (non-whitespace) code character
  let prevSig2 = ''; // significant character before prevSig
  let prevWord = ''; // identifier token immediately before cursor

  const emit = (ch: string) => {
    out += ch;
  };

  /** Emit one code-mode character and update prev-token tracking. */
  const emitCode = (ch: string) => {
    emit(ch);
    if (ch === '\n') {
      prevSig2 = prevSig;
      prevSig = '\n';
      prevWord = '';
    } else if (/[A-Za-z0-9_$]/.test(ch)) {
      const prevCh = i > 0 ? (source[i - 1] ?? '') : '';
      prevWord = prevCh && /[A-Za-z0-9_$]/.test(prevCh) ? prevWord + ch : ch;
      prevSig2 = prevSig;
      prevSig = ch;
    } else if (!/\s/.test(ch)) {
      prevSig2 = prevSig;
      prevSig = ch;
      prevWord = '';
    }
  };

  const pythonPrefixIsRaw = (pos: number): boolean => {
    let j = pos - 1;
    let prefix = '';
    while (j >= 0 && /[A-Za-z]/.test(source[j] ?? '') && prefix.length < 3) {
      prefix = (source[j] ?? '') + prefix;
      j -= 1;
    }
    if (!/^[rRbBfFuU]{1,3}$/.test(prefix)) return false;
    if (j >= 0 && /[A-Za-z0-9_]/.test(source[j] ?? '')) return false;
    return /r/i.test(prefix);
  };

  /** Same-line balanced scan for a regex closing '/': honours \ escapes and […] classes. */
  const scanRegexClosing = (start: number): boolean => {
    let inClass = false;
    for (let j = start + 1; j < n; j += 1) {
      const c = source[j] ?? '';
      if (c === '\n') return false;
      if (c === '\\') {
        j += 1;
        continue;
      }
      if (c === '[') inClass = true;
      else if (c === ']') inClass = false;
      else if (c === '/' && !inClass) return true;
    }
    return false;
  };

  const regexContextAllows = (): boolean => {
    // i++ / 2 and i-- / 2 are division, never the start of a regex literal.
    if (
      (prevSig === '+' && prevSig2 === '+') ||
      (prevSig === '-' && prevSig2 === '-')
    ) {
      return false;
    }
    return REGEX_ALLOWED_AFTER.has(prevSig) || REGEX_ALLOWED_WORDS.has(prevWord);
  };

  while (i < n) {
    const ch = source[i] ?? '';
    const next = source[i + 1] ?? '';

    if (mode === 'line') {
      if (ch === '\n') {
        mode = 'code';
        emit(ch);
        prevSig2 = prevSig;
        prevSig = '\n';
        prevWord = '';
      }
      i += 1;
      continue;
    }

    if (mode === 'block') {
      if (ch === '*' && next === '/') {
        if (nestedBlock && blockDepth > 1) {
          blockDepth -= 1;
          i += 2;
          continue;
        }
        blockDepth = 0;
        mode = 'code';
        i += 2;
        continue;
      }
      if (nestedBlock && ch === '/' && next === '*') {
        blockDepth += 1;
        i += 2;
        continue;
      }
      if (ch === '\n') emit('\n');
      i += 1;
      continue;
    }

    if (mode === 'htmlcomment') {
      if (source.startsWith('-->', i)) {
        i += 3;
        mode = 'code';
        prevSig = 'x';
        prevWord = '';
        continue;
      }
      if (ch === '\n') emit('\n');
      i += 1;
      continue;
    }

    if (mode === 'textblock') {
      // Java """…""" — verbatim until the next """, escapes consumed in pairs
      // so \"\"\" does not terminate the block.
      if (ch === '\\' && i + 1 < n) {
        emit(ch);
        emit(next);
        i += 2;
        continue;
      }
      if (source.startsWith('"""', i)) {
        emit('"""');
        i += 3;
        mode = 'code';
        prevSig = 'x';
        prevWord = '';
        continue;
      }
      emit(ch);
      i += 1;
      continue;
    }

    if (mode === 'rawdelim') {
      // C++ R"delim(…)delim" and Rust r#"…"# — verbatim until terminator.
      if (rawTerminator && source.startsWith(rawTerminator, i)) {
        emit(rawTerminator);
        i += rawTerminator.length;
        mode = 'code';
        rawTerminator = '';
        prevSig = 'x';
        prevWord = '';
        continue;
      }
      emit(ch);
      i += 1;
      continue;
    }

    if (mode === 'sq' || mode === 'dq' || mode === 'raw') {
      const isRaw = mode === 'raw';
      if (!isRaw && !rawString && ch === '\\' && i + 1 < n) {
        emit(ch);
        emit(source[i + 1] ?? '');
        i += 2;
        continue;
      }
      if (triple && isPythonLike) {
        if (source.slice(i, i + 3) === quote.repeat(3)) {
          emit(source.slice(i, i + 3));
          i += 3;
          mode = 'code';
          triple = false;
          prevSig = 'x';
          prevWord = '';
          continue;
        }
        emit(ch);
        i += 1;
        continue;
      }
      if (ch === quote) {
        emit(ch);
        i += 1;
        mode = 'code';
        prevSig = 'x';
        prevWord = '';
        continue;
      }
      if (ch === '\n' && (mode === 'sq' || mode === 'dq')) {
        // Unterminated single-line string: bail back to code at newline.
        mode = 'code';
        continue;
      }
      emit(ch);
      i += 1;
      continue;
    }

    if (mode === 'tpl') {
      if (ch === '\\' && i + 1 < n) {
        emit(ch);
        emit(source[i + 1] ?? '');
        i += 2;
        continue;
      }
      if (ch === '$' && next === '{') {
        emit('${');
        interpStack.push(0);
        mode = 'code';
        prevSig = '{';
        prevWord = '';
        i += 2;
        continue;
      }
      if (ch === '`') {
        emit(ch);
        i += 1;
        mode = 'code';
        prevSig = 'x';
        prevWord = '';
        continue;
      }
      emit(ch);
      i += 1;
      continue;
    }

    if (mode === 'regex') {
      if (ch === '\\' && i + 1 < n) {
        emit(ch);
        emit(source[i + 1] ?? '');
        i += 2;
        continue;
      }
      if (ch === '[') regexInClass = true;
      if (ch === ']') regexInClass = false;
      emit(ch);
      i += 1;
      if (ch === '/' && !regexInClass) {
        while (i < n && /[a-z]/i.test(source[i] ?? '')) {
          emit(source[i] ?? '');
          i += 1;
        }
        mode = 'code';
        prevSig = 'x';
        prevWord = '';
      }
      continue;
    }

    // ---- code mode ----

    // JSX text: everything is verbatim until '{' (expression), '}' closing
    // one, or '<' starting the next tag. Comment markers in text are data.
    if (isJsx && jsxText) {
      if (ch === '{') {
        jsxExprDepth += 1;
        jsxText = false;
        emitCode(ch);
        i += 1;
        continue;
      }
      if (ch === '}') {
        emitCode(ch);
        if (jsxExprDepth > 0) jsxExprDepth -= 1;
        // Closing the surrounding expression container returns us to the
        // enclosing element's text (if any), mirroring the code-mode path.
        if (jsxExprDepth === 0) jsxText = jsxStack.length > 0;
        i += 1;
        continue;
      }
      if (ch === '<') {
        jsxText = false;
        prevSig = '>';
        prevWord = '';
        // fall through: tag detection below
      } else {
        emit(ch);
        i += 1;
        continue;
      }
    }

    // HTML comments (Vue/Svelte/HTML)
    if (isHtmlLike && source.startsWith('<!--', i)) {
      mode = 'htmlcomment';
      i += 4;
      continue;
    }

    // Line comments. PHP 8 attributes #[…] are code, not #-comments.
    if (slashLineComments && ch === '/' && next === '/') {
      mode = 'line';
      i += 2;
      continue;
    }
    if (hashComments && ch === '#' && !(family === 'php' && next === '[')) {
      mode = 'line';
      i += 1;
      continue;
    }
    if (sqlLineComments && ch === '-' && next === '-') {
      mode = 'line';
      i += 2;
      continue;
    }
    // Block comments (including SQL /* … */)
    if (blockComments && ch === '/' && next === '*') {
      mode = 'block';
      blockDepth = 1;
      i += 2;
      continue;
    }
    // Ruby =begin/=end blocks (including at byte 0)
    if (isRuby && (out === '' || out.endsWith('\n')) && source.startsWith('=begin', i)) {
      const after = source[i + 6] ?? '';
      if (after === '' || after === ' ' || after === '\t' || after === '\n' || after === '\r') {
        const endIdx = source.indexOf('=end', i);
        const skipped = endIdx === -1 ? source.slice(i) : source.slice(i, endIdx + 4);
        emit(skipped.split('\n').map(() => '').join('\n'));
        i += skipped.length;
        continue;
      }
    }

    // Java text blocks """…"""
    if (isJava && source.startsWith('"""', i)) {
      emit('"""');
      i += 3;
      mode = 'textblock';
      continue;
    }

    // Rust raw strings: r"…", r#"…"#, r##"…"## (optional b prefix), no escapes.
    if (family === 'rust' && (ch === 'r' || ch === 'b')) {
      const before = i > 0 ? (source[i - 1] ?? '') : '';
      if (!/[A-Za-z0-9_]/.test(before)) {
        const m = /^(?:b)?r(#*)"/.exec(source.slice(i, i + 24));
        if (m) {
          emit(m[0]);
          i += m[0].length;
          rawTerminator = `"${m[1] ?? ''}`;
          mode = 'rawdelim';
          continue;
        }
      }
    }

    // C++ raw strings: [u8|u|U|L]R"delim( … )delim" — verbatim, no escapes.
    if (isCppRaw && (ch === 'R' || ch === 'u' || ch === 'U' || ch === 'L')) {
      const before = i > 0 ? (source[i - 1] ?? '') : '';
      if (!/[A-Za-z0-9_]/.test(before)) {
        const m = /^(?:u8|u|U|L)?R"([^ \t()\\"]{0,16})\(/.exec(source.slice(i, i + 40));
        if (m) {
          emit(m[0]);
          i += m[0].length;
          rawTerminator = `)${m[1] ?? ''}"`;
          mode = 'rawdelim';
          continue;
        }
      }
    }

    // JSX tag-open detection: '<' followed by a tag-ish char in a context
    // where a JSX element may start (not a '<' comparison).
    if (isJsx && ch === '<') {
      const tagStart = /[A-Za-z_]/.test(next) || next === '/' || next === '>' || next === '!';
      const ctxAllows =
        prevSig === '' ||
        prevSig === '\n' ||
        prevSig === '>' ||
        '({[,;:=!?&|'.includes(prevSig) ||
        REGEX_ALLOWED_WORDS.has(prevWord);
      if (tagStart && ctxAllows) {
        let j = i + 1;
        let closing = false;
        if (source[j] === '/') {
          closing = true;
          j += 1;
        }
        let name = '';
        while (j < n && /[A-Za-z0-9_.:-]/.test(source[j] ?? '')) {
          name += source[j] ?? '';
          j += 1;
        }
        pendingJsxTag = { name, closing };
        jsxTagOpen = true;
        jsxTagBraceDepth = 0;
      }
    }

    // String entry
    if (ch === "'" || ch === '"') {
      // Rust: decide char literal ('x', '\n', '\'') vs lifetime ('a, 'static)
      if (family === 'rust' && ch === "'") {
        const slice = source.slice(i, i + 5);
        const isChar = /^'(\\.|[^'\\\n])'/.test(slice);
        emit(ch);
        i += 1;
        if (isChar) {
          mode = 'sq';
          quote = "'";
          rawString = false;
          triple = false;
        } else {
          prevSig = "'";
          prevWord = '';
        }
        continue;
      }
      emit(ch);
      rawString = isPythonLike ? pythonPrefixIsRaw(i) : false;
      triple = false;
      if (isPythonLike && source.slice(i, i + 3) === ch.repeat(3)) {
        triple = true;
        emit(source.slice(i + 1, i + 3));
        i += 3;
      } else {
        i += 1;
      }
      quote = ch;
      mode = ch === "'" ? 'sq' : 'dq';
      continue;
    }
    if (ch === '`') {
      emit(ch);
      i += 1;
      if (isJsLike) {
        mode = 'tpl';
      } else {
        // Go (and any non-JS) raw string: no escapes, no interpolation.
        mode = 'raw';
        quote = '`';
      }
      continue;
    }
    // JS/TS regex literal: context must permit it, postfix ++/-- must not
    // trigger it, and a closing '/' must exist on the same line.
    if (
      isJsLike &&
      ch === '/' &&
      next !== '/' &&
      next !== '*' &&
      !(jsxTagOpen && jsxTagBraceDepth === 0) &&
      regexContextAllows() &&
      scanRegexClosing(i)
    ) {
      emit(ch);
      regexInClass = false;
      mode = 'regex';
      i += 1;
      continue;
    }

    // Template interpolation brace accounting
    if (interpStack.length > 0) {
      if (ch === '{') interpStack[interpStack.length - 1] = (interpStack[interpStack.length - 1] ?? 0) + 1;
      if (ch === '}') {
        const depth = interpStack[interpStack.length - 1] ?? 0;
        if (depth === 0) {
          interpStack.pop();
          emit(ch);
          prevSig = 'x';
          prevWord = '';
          mode = 'tpl';
          i += 1;
          continue;
        }
        interpStack[interpStack.length - 1] = depth - 1;
      }
    }

    // JSX tag accounting: '{' inside a tag (attribute expressions) defers
    // the closing '>'; a '>' at brace depth 0 (and not '=>') ends the tag
    // and enters JSX text.
    if (isJsx && jsxTagOpen) {
      if (ch === '{') {
        jsxTagBraceDepth += 1;
      } else if (ch === '}') {
        if (jsxTagBraceDepth > 0) jsxTagBraceDepth -= 1;
      } else if (ch === '>' && jsxTagBraceDepth === 0 && (source[i - 1] ?? '') !== '=') {
        emitCode(ch);
        jsxTagOpen = false;
        const tag = pendingJsxTag;
        pendingJsxTag = null;
        if (tag?.closing) {
          // Restore the expression depth saved when this element opened,
          // before deciding whether parent text resumes.
          const savedDepth = jsxExprStack.pop();
          if (savedDepth !== undefined) jsxExprDepth = savedDepth;
          const idx = jsxStack.lastIndexOf(tag.name);
          if (idx >= 0) jsxStack.splice(idx, 1);
          else if (jsxStack.length > 0) jsxStack.pop();
          jsxText = jsxStack.length > 0;
        } else if ((source[i - 1] ?? '') === '/') {
          // Self-closing tag: no element is entered, so nothing was pushed
          // (its attribute braces self-balance within the tag). Resume the
          // parent element's text, if any, with the depth untouched.
          jsxText = jsxStack.length > 0;
        } else {
          // Entering element text: save the surrounding expression depth
          // and start this element's text with a fresh depth of 0.
          jsxExprStack.push(jsxExprDepth);
          jsxExprDepth = 0;
          jsxStack.push(tag?.name ?? '');
          jsxText = true;
        }
        i += 1;
        continue;
      }
    }

    // JSX expression containers opened from text: track braces in code
    // mode and resume JSX text when the container's closing '}' lands.
    if (isJsx && jsxExprDepth > 0 && !jsxText) {
      if (ch === '{') {
        jsxExprDepth += 1;
      } else if (ch === '}') {
        jsxExprDepth -= 1;
        emitCode(ch);
        if (jsxExprDepth === 0) jsxText = jsxStack.length > 0;
        i += 1;
        continue;
      }
    }

    emitCode(ch);
    i += 1;
  }

  // Cleanup: trim trailing whitespace per line, collapse 3+ blank lines to 2,
  // drop leading blank lines left by stripped header comments.
  const cleaned = out
    .split('\n')
    .map((line) => line.replace(/[ \t]+$/, ''))
    .join('\n')
    .replace(/\n{3,}/g, '\n\n')
    .replace(/^\n+/, '');
  return cleaned.trimEnd();
}
