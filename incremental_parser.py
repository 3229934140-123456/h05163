from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from enum import Enum, auto
import copy


class NodeKind(Enum):
    ROOT = auto()
    PROGRAM = auto()
    STMT_ASSIGN = auto()
    STMT_PRINT = auto()
    EXPR_BINARY = auto()
    EXPR_UNARY = auto()
    EXPR_NUMBER = auto()
    EXPR_IDENT = auto()
    EXPR_PAREN = auto()
    TOKEN = auto()


@dataclass
class Span:
    start: int
    end: int

    def __post_init__(self):
        if self.start > self.end:
            self.start, self.end = self.end, self.start

    @property
    def length(self) -> int:
        return self.end - self.start

    def contains(self, pos: int) -> bool:
        return self.start <= pos < self.end

    def contains_inclusive(self, pos: int) -> bool:
        return self.start <= pos <= self.end

    def overlaps(self, other: 'Span') -> bool:
        return self.start < other.end and other.start < self.end

    def shift(self, offset: int) -> 'Span':
        return Span(self.start + offset, self.end + offset)

    def __repr__(self) -> str:
        return f"[{self.start}..{self.end})"


@dataclass
class Token:
    kind: str
    value: str
    span: Span

    def __repr__(self) -> str:
        return f"Token({self.kind}, '{self.value}', {self.span})"


@dataclass
class SyntaxNode:
    kind: NodeKind
    span: Span
    children: List['SyntaxNode'] = field(default_factory=list)
    value: Optional[str] = None
    token: Optional[Token] = None
    reused: bool = False

    def get_text(self, source: str) -> str:
        return source[self.span.start:self.span.end]

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()

    def pretty_print(self, indent: int = 0, source: Optional[str] = None) -> str:
        prefix = "  " * indent
        marker = " [REUSED]" if self.reused else ""
        text_info = ""
        if source and 0 < self.span.length < 60:
            try:
                text_info = f" text='{self.get_text(source)}'"
            except Exception:
                pass
        result = f"{prefix}{self.kind.name}{marker} {self.span}{text_info}"
        if self.value:
            result += f" value='{self.value}'"
        result += "\n"
        for child in self.children:
            result += child.pretty_print(indent + 1, source)
        return result


class Lexer:
    KEYWORDS = {'print', 'var'}

    def __init__(self, source: str):
        self.source = source
        self.pos = 0

    def peek(self, offset: int = 0) -> str:
        p = self.pos + offset
        if p < len(self.source):
            return self.source[p]
        return '\0'

    def advance(self) -> str:
        ch = self.source[self.pos]
        self.pos += 1
        return ch

    def skip_whitespace(self):
        while self.pos < len(self.source) and self.source[self.pos].isspace():
            self.pos += 1

    def read_number(self) -> Token:
        start = self.pos
        while self.pos < len(self.source) and (self.source[self.pos].isdigit() or self.source[self.pos] == '.'):
            self.pos += 1
        value = self.source[start:self.pos]
        return Token('NUMBER', value, Span(start, self.pos))

    def read_ident(self) -> Token:
        start = self.pos
        while self.pos < len(self.source) and (self.source[self.pos].isalnum() or self.source[self.pos] == '_'):
            self.pos += 1
        value = self.source[start:self.pos]
        kind = 'KEYWORD' if value in self.KEYWORDS else 'IDENT'
        return Token(kind, value, Span(start, self.pos))

    def next_token(self) -> Token:
        self.skip_whitespace()
        if self.pos >= len(self.source):
            return Token('EOF', '', Span(self.pos, self.pos))

        start = self.pos
        ch = self.peek()

        if ch.isdigit():
            return self.read_number()
        if ch.isalpha() or ch == '_':
            return self.read_ident()

        self.advance()
        if ch in '+-*/=()':
            kind = {'+': 'PLUS', '-': 'MINUS', '*': 'STAR', '/': 'SLASH',
                    '=': 'EQUALS', '(': 'LPAREN', ')': 'RPAREN'}[ch]
            return Token(kind, ch, Span(start, self.pos))
        if ch == ';':
            return Token('SEMI', ch, Span(start, self.pos))

        return Token('ERROR', ch, Span(start, self.pos))

    def tokenize(self) -> List[Token]:
        tokens = []
        while True:
            tok = self.next_token()
            tokens.append(tok)
            if tok.kind == 'EOF':
                break
        return tokens


class Parser:
    def __init__(self, source: str, start_pos: int = 0):
        self.lexer = Lexer(source)
        self.lexer.pos = start_pos
        self.tokens: List[Token] = []
        self.pos = 0
        self.start_pos = start_pos
        self._prime()

    def _prime(self):
        self.tokens.append(self.lexer.next_token())

    def current(self) -> Token:
        return self.tokens[self.pos]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        while self.pos >= len(self.tokens):
            self.tokens.append(self.lexer.next_token())
        return tok

    def expect(self, kind: str) -> Token:
        tok = self.current()
        if tok.kind != kind:
            raise SyntaxError(f"Expected {kind}, got {tok.kind} at {tok.span}")
        return self.advance()

    def parse_program(self) -> SyntaxNode:
        start = self.current().span.start
        children = []
        while self.current().kind != 'EOF':
            stmt = self.parse_statement()
            children.append(stmt)
        end = self.tokens[-1].span.end if self.tokens else start
        if not children:
            end = self.start_pos
        return SyntaxNode(NodeKind.PROGRAM, Span(start, end), children)

    def parse_statement(self) -> SyntaxNode:
        tok = self.current()
        if tok.kind == 'KEYWORD' and tok.value == 'print':
            return self.parse_print_stmt()
        if tok.kind == 'KEYWORD' and tok.value == 'var':
            return self.parse_assign_stmt(is_var=True)
        if tok.kind == 'IDENT':
            return self.parse_assign_stmt(is_var=False)
        raise SyntaxError(f"Unexpected token: {tok}")

    def parse_print_stmt(self) -> SyntaxNode:
        start = self.current().span.start
        print_kw = self.advance()
        expr = self.parse_expression()
        semi = self.expect('SEMI')
        return SyntaxNode(
            NodeKind.STMT_PRINT,
            Span(start, semi.span.end),
            [self._make_token_node(print_kw), expr, self._make_token_node(semi)]
        )

    def parse_assign_stmt(self, is_var: bool) -> SyntaxNode:
        start = self.current().span.start
        var_kw_tok = None
        if is_var:
            var_kw_tok = self.advance()
        ident = self.expect('IDENT')
        eq = self.expect('EQUALS')
        expr = self.parse_expression()
        semi = self.expect('SEMI')
        children = []
        if var_kw_tok:
            children.append(self._make_token_node(var_kw_tok))
        children.extend([self._make_token_node(ident), self._make_token_node(eq),
                         expr, self._make_token_node(semi)])
        return SyntaxNode(NodeKind.STMT_ASSIGN, Span(start, semi.span.end), children,
                          value=ident.value)

    def parse_expression(self) -> SyntaxNode:
        return self.parse_additive()

    def parse_additive(self) -> SyntaxNode:
        left = self.parse_multiplicative()
        while self.current().kind in ('PLUS', 'MINUS'):
            op = self.advance()
            right = self.parse_multiplicative()
            left = SyntaxNode(
                NodeKind.EXPR_BINARY,
                Span(left.span.start, right.span.end),
                [left, self._make_token_node(op), right],
                value=op.value
            )
        return left

    def parse_multiplicative(self) -> SyntaxNode:
        left = self.parse_unary()
        while self.current().kind in ('STAR', 'SLASH'):
            op = self.advance()
            right = self.parse_unary()
            left = SyntaxNode(
                NodeKind.EXPR_BINARY,
                Span(left.span.start, right.span.end),
                [left, self._make_token_node(op), right],
                value=op.value
            )
        return left

    def parse_unary(self) -> SyntaxNode:
        if self.current().kind == 'MINUS':
            start = self.current().span.start
            op = self.advance()
            operand = self.parse_unary()
            return SyntaxNode(
                NodeKind.EXPR_UNARY,
                Span(start, operand.span.end),
                [self._make_token_node(op), operand],
                value=op.value
            )
        return self.parse_primary()

    def parse_primary(self) -> SyntaxNode:
        tok = self.current()
        if tok.kind == 'NUMBER':
            self.advance()
            return SyntaxNode(NodeKind.EXPR_NUMBER, tok.span,
                              [self._make_token_node(tok)], value=tok.value)
        if tok.kind == 'IDENT':
            self.advance()
            return SyntaxNode(NodeKind.EXPR_IDENT, tok.span,
                              [self._make_token_node(tok)], value=tok.value)
        if tok.kind == 'LPAREN':
            start = tok.span.start
            self.advance()
            expr = self.parse_expression()
            rparen = self.expect('RPAREN')
            return SyntaxNode(NodeKind.EXPR_PAREN, Span(start, rparen.span.end),
                              [self._make_token_node(tok), expr, self._make_token_node(rparen)])
        raise SyntaxError(f"Unexpected token in primary: {tok}")

    def _make_token_node(self, tok: Token) -> SyntaxNode:
        return SyntaxNode(NodeKind.TOKEN, tok.span, value=tok.value, token=tok)


class EditType(Enum):
    INSERT = auto()
    DELETE = auto()


@dataclass
class Edit:
    type: EditType
    position: int
    text: str = ""
    length: int = 0

    @property
    def delta(self) -> int:
        if self.type == EditType.INSERT:
            return len(self.text)
        return -self.length


def mark_reused(node: SyntaxNode):
    node.reused = True
    for child in node.children:
        mark_reused(child)


def shift_subtree(node: SyntaxNode, offset: int) -> SyntaxNode:
    if offset == 0:
        return node
    node.span = node.span.shift(offset)
    if node.token:
        node.token = Token(node.token.kind, node.token.value,
                           node.token.span.shift(offset))
    for child in node.children:
        shift_subtree(child, offset)
    return node


class IncrementalParser:
    def __init__(self):
        self.source: str = ""
        self.tree: Optional[SyntaxNode] = None

    def parse_full(self, source: str) -> SyntaxNode:
        self.source = source
        parser = Parser(source)
        self.tree = parser.parse_program()
        return self.tree

    def find_affected_range(self, tree: SyntaxNode, edit: Edit) -> Tuple[int, int]:
        affected_start = edit.position
        if edit.type == EditType.INSERT:
            affected_end = edit.position
        else:
            affected_end = edit.position + edit.length

        edit_span = Span(affected_start, max(affected_start, affected_end))

        min_start = tree.span.end
        max_end = tree.span.start
        found = False

        def walk_children(node: SyntaxNode):
            nonlocal min_start, max_end, found
            for child in node.children:
                touches = False
                if edit.type == EditType.INSERT:
                    touches = child.span.contains_inclusive(edit.position) or \
                              (child.span.start <= edit.position <= child.span.end)
                else:
                    touches = child.span.overlaps(edit_span) or \
                              child.span.contains_inclusive(affected_start) or \
                              child.span.contains_inclusive(max(0, affected_end - 1))

                if touches:
                    found = True
                    min_start = min(min_start, child.span.start)
                    max_end = max(max_end, child.span.end)
                walk_children(child)

        walk_children(tree)

        if not found:
            return edit.position, edit.position

        return min_start, max_end

    def find_stmt_boundary(self, source: str, range_start: int, range_end: int) -> Tuple[int, int]:
        boundary_start = range_start
        while boundary_start > 0 and source[boundary_start - 1] not in ('\n', ';'):
            boundary_start -= 1

        boundary_end = range_end
        while boundary_end < len(source) and source[boundary_end] not in ('\n', ';'):
            boundary_end += 1
        if boundary_end < len(source) and source[boundary_end] == ';':
            boundary_end += 1

        return boundary_start, boundary_end

    def collect_stmt_reusable(self, tree: SyntaxNode, edit: Edit,
                                boundary_start: int, boundary_end: int) -> Tuple[List[SyntaxNode], List[SyntaxNode]]:
        before_stmts: List[SyntaxNode] = []
        after_stmts: List[SyntaxNode] = []
        delta = edit.delta

        for stmt in tree.children:
            if stmt.span.end <= boundary_start:
                shift = 0
                if edit.type == EditType.DELETE and stmt.span.start >= edit.position + edit.length:
                    shift = delta
                elif edit.type == EditType.INSERT and stmt.span.start > edit.position:
                    shift = delta
                cloned = copy.deepcopy(stmt)
                shift_subtree(cloned, shift)
                mark_reused(cloned)
                before_stmts.append(cloned)
            elif stmt.span.start >= boundary_end:
                cloned = copy.deepcopy(stmt)
                shift_subtree(cloned, delta)
                mark_reused(cloned)
                after_stmts.append(cloned)

        return before_stmts, after_stmts

    def collect_expr_reusable(self, stmt: SyntaxNode, edit: Edit,
                                range_start: int, range_end: int) -> Tuple[List[SyntaxNode], List[SyntaxNode]]:
        before: List[SyntaxNode] = []
        after: List[SyntaxNode] = []
        delta = edit.delta

        def compute_shift(node: SyntaxNode) -> int:
            if edit.type == EditType.INSERT:
                return delta if node.span.start > edit.position else 0
            else:
                if node.span.end <= edit.position:
                    return 0
                elif node.span.start >= edit.position + edit.length:
                    return delta
                return 0

        def visit(node: SyntaxNode):
            if node.span.end <= range_start:
                cloned = copy.deepcopy(node)
                shift_subtree(cloned, compute_shift(node))
                mark_reused(cloned)
                before.append(cloned)
            elif node.span.start >= range_end:
                cloned = copy.deepcopy(node)
                shift_subtree(cloned, delta)
                mark_reused(cloned)
                after.append(cloned)
            else:
                for child in node.children:
                    visit(child)

        for child in stmt.children:
            visit(child)

        return before, after

    def map_pos_to_new(self, old_pos: int, edit: Edit) -> int:
        if edit.type == EditType.INSERT:
            if old_pos <= edit.position:
                return old_pos
            return old_pos + len(edit.text)
        else:
            if old_pos <= edit.position:
                return old_pos
            if old_pos >= edit.position + edit.length:
                return old_pos - edit.length
            return edit.position

    def apply_edit(self, edit: Edit) -> SyntaxNode:
        if self.tree is None:
            raise ValueError("No existing tree. Call parse_full() first.")

        if edit.type == EditType.INSERT:
            new_source = self.source[:edit.position] + edit.text + self.source[edit.position:]
        else:
            new_source = self.source[:edit.position] + self.source[edit.position + edit.length:]

        if not self.tree.children:
            return self.parse_full(new_source)

        range_start, range_end = self.find_affected_range(self.tree, edit)
        boundary_start, boundary_end = self.find_stmt_boundary(
            self.source, range_start, range_end)
        boundary_start_new = self.map_pos_to_new(boundary_start, edit)
        boundary_end_new = self.map_pos_to_new(boundary_end, edit)

        before_stmts, after_stmts = self.collect_stmt_reusable(
            self.tree, edit, boundary_start, boundary_end)

        affected_stmt = None
        range_start_new = self.map_pos_to_new(range_start, edit)
        for stmt in self.tree.children:
            if stmt.span.start <= edit.position < stmt.span.end or \
               (edit.type == EditType.DELETE and stmt.span.overlaps(
                   Span(edit.position, edit.position + edit.length))):
                affected_stmt = stmt
                break

        try:
            reparsed = []
            reparse_text = new_source[boundary_start_new:boundary_end_new]

            if reparse_text.strip():
                if affected_stmt and affected_stmt.kind in (NodeKind.STMT_PRINT, NodeKind.STMT_ASSIGN):
                    expr_before, expr_after = self.collect_expr_reusable(
                        affected_stmt, edit, range_start, range_end)

                    if expr_before or expr_after:
                        try:
                            expr_parser = Parser(new_source, start_pos=range_start_new)
                            new_expr = None
                            if expr_parser.current().kind != 'EOF' and \
                               expr_parser.current().span.start < boundary_end_new:
                                new_expr = expr_parser.parse_expression()

                            if new_expr is not None:
                                combined = expr_before + [new_expr] + expr_after
                                s = min(n.span.start for n in combined)
                                e = max(n.span.end for n in combined)
                                new_stmt = SyntaxNode(
                                    affected_stmt.kind, Span(s, e), combined,
                                    value=affected_stmt.value)
                                reparsed = [new_stmt]
                        except SyntaxError:
                            reparsed = []

                if not reparsed:
                    parser = Parser(new_source, start_pos=boundary_start_new)
                    while parser.current().kind != 'EOF' and \
                          parser.current().span.start < boundary_end_new:
                        try:
                            reparsed.append(parser.parse_statement())
                        except SyntaxError:
                            break

                if not reparsed:
                    return self.parse_full(new_source)
            else:
                reparsed = []

            combined_children = before_stmts + reparsed + after_stmts

            if combined_children:
                overall_start = min(n.span.start for n in combined_children)
                overall_end = max(n.span.end for n in combined_children)
            else:
                overall_start = 0
                overall_end = len(new_source)

            new_tree = SyntaxNode(NodeKind.PROGRAM, Span(overall_start, overall_end),
                                  combined_children)
            self.source = new_source
            self.tree = new_tree
            return new_tree

        except Exception:
            return self.parse_full(new_source)

    def insert(self, position: int, text: str) -> SyntaxNode:
        return self.apply_edit(Edit(EditType.INSERT, position, text=text))

    def delete(self, position: int, length: int) -> SyntaxNode:
        return self.apply_edit(Edit(EditType.DELETE, position, length=length))


def count_reused_nodes(tree: SyntaxNode) -> Tuple[int, int]:
    total = 0
    reused = 0
    for node in tree.walk():
        total += 1
        if node.reused:
            reused += 1
    return reused, total


def verify_tree_spans(tree: SyntaxNode, source: str) -> List[str]:
    errors = []
    for node in tree.walk():
        if node.span.start < 0 or node.span.end > len(source):
            errors.append(f"{node.kind} span {node.span} out of bounds (len={len(source)})")
        elif node.kind != NodeKind.PROGRAM and node.span.length > 0:
            try:
                text = source[node.span.start:node.span.end]
                if not text and node.kind != NodeKind.TOKEN:
                    errors.append(f"{node.kind} span {node.span} has empty text")
            except Exception as e:
                errors.append(f"{node.kind} span {node.span} error: {e}")
    return errors


def demo():
    print("=" * 70)
    print("  增量解析引擎演示 (Incremental Parser Engine Demo)")
    print("=" * 70)

    inc_parser = IncrementalParser()

    print("\n" + "-" * 50)
    print("【第1步】全量解析初始程序")
    print("-" * 50)
    source1 = """\
var x = 10;
var y = 20;
print x + y;
"""
    print("源代码:")
    for i, line in enumerate(source1.split('\n')):
        print(f"  {i+1:2d}: {line}")

    tree1 = inc_parser.parse_full(source1)
    print("\n语法树:")
    print(tree1.pretty_print(source=source1))

    reused1, total1 = count_reused_nodes(tree1)
    errors1 = verify_tree_spans(tree1, source1)
    print(f"节点统计: 总计 {total1} 个 (首次解析，无复用)")
    if errors1:
        print(f"警告: {len(errors1)} 个 span 错误")

    print("\n" + "-" * 50)
    print("【第2步】增量编辑: 在第3行将 'x + y' 改为 'x * y + 5'")
    print("-" * 50)

    edit_pos = source1.find("+ y")
    edit_len = len("+ y")
    print(f"编辑: DELETE [{edit_pos}..{edit_pos + edit_len}) = '{source1[edit_pos:edit_pos+edit_len]}'")
    print(f"然后: INSERT at {edit_pos} = '* y + 5'")

    tree2 = inc_parser.delete(edit_pos, edit_len)
    tree2 = inc_parser.insert(edit_pos, "* y + 5")

    source2 = inc_parser.source
    print("\n新源代码:")
    for i, line in enumerate(source2.split('\n')):
        print(f"  {i+1:2d}: {line}")

    print("\n新语法树 (标记 [REUSED] = 复用节点):")
    print(tree2.pretty_print(source=source2))

    reused2, total2 = count_reused_nodes(tree2)
    errors2 = verify_tree_spans(tree2, source2)
    print(f"节点统计: 复用 {reused2}/{total2} 个节点, 复用率 {reused2/total2*100:.1f}%")
    if errors2:
        print(f"警告: {len(errors2)} 个 span 错误")
        for e in errors2[:5]:
            print(f"  - {e}")

    print("\n" + "-" * 50)
    print("【第3步】增量编辑: 在第2行后插入新语句 'var z = x * 2;'")
    print("-" * 50)

    line2_end = source2.find('\n', source2.find('\n') + 1)
    insert_pos = line2_end + 1
    new_line = "var z = x * 2;\n"
    print(f"插入位置: {insert_pos}")
    print(f"插入内容: '{new_line.strip()}'")

    tree3 = inc_parser.insert(insert_pos, new_line)
    source3 = inc_parser.source

    print("\n新源代码:")
    for i, line in enumerate(source3.split('\n')):
        print(f"  {i+1:2d}: {line}")

    print("\n新语法树:")
    print(tree3.pretty_print(source=source3))

    reused3, total3 = count_reused_nodes(tree3)
    errors3 = verify_tree_spans(tree3, source3)
    print(f"节点统计: 复用 {reused3}/{total3} 个节点, 复用率 {reused3/total3*100:.1f}%")
    if errors3:
        print(f"警告: {len(errors3)} 个 span 错误")

    print("\n" + "-" * 50)
    print("【第4步】增量编辑: 删除第1行的 'var x = 10;'")
    print("-" * 50)

    line1_end = source3.find('\n') + 1
    print(f"删除范围: [0..{line1_end}) = '{source3[:line1_end].rstrip()}'")

    tree4 = inc_parser.delete(0, line1_end)
    source4 = inc_parser.source

    print("\n新源代码:")
    for i, line in enumerate(source4.split('\n')):
        print(f"  {i+1:2d}: {line}")

    print("\n新语法树:")
    print(tree4.pretty_print(source=source4))

    reused4, total4 = count_reused_nodes(tree4)
    errors4 = verify_tree_spans(tree4, source4)
    print(f"节点统计: 复用 {reused4}/{total4} 个节点, 复用率 {reused4/total4*100:.1f}%")
    if errors4:
        print(f"警告: {len(errors4)} 个 span 错误")

    print("\n" + "=" * 70)
    print("  技术原理解释")
    print("=" * 70)

    explanation = """
1. 【语法树节点的文本范围记录】
   每个 SyntaxNode 包含 span: Span(start, end) 字段，记录该节点在源文
   档中覆盖的字符区间 [start, end)。叶子节点（TOKEN 节点）的 span 与对应
   Token 的 span 一致；内部节点的 span 为其所有子节点 span 的并集。
   
   示例: "var x = 10;" 解析后:
   - STMT_ASSIGN span [0..11)
     - TOKEN 'var'     [0..3)
     - TOKEN 'x'       [4..5)
     - TOKEN '='       [6..7)
     - EXPR_NUMBER '10' [8..10)
     - TOKEN ';'       [10..11)

2. 【编辑如何定位受影响的最小子树】
   find_affected_range() 方法:
   - 计算编辑影响区间: INSERT 为 [pos, pos)，DELETE 为 [pos, pos+len)
   - 遍历整棵树所有节点，找到 span 与影响区间相交/包含的节点
   - 取这些节点 span 的最小 start 和最大 end 作为受影响范围
   - 这保证了所有可能被编辑破坏的节点都被包含在内

3. 【编辑点之外子树的复用与位置偏移】
   collect_stmt_reusable() 和 collect_expr_reusable():
   - 语句级复用: 将 PROGRAM 子节点分为
     * stmt.span.end <= boundary_start (编辑之前语句)
     * stmt.span.start >= boundary_end (编辑之后语句)
     * 其余为受影响语句需重解析
   - 表达式级复用: 在受影响语句内，将子节点按 expr_range 分 before/after
   - 位置偏移 shift_subtree():
     * 编辑位置之前的节点: shift = 0（不变）
     * 编辑位置之后的节点: shift = delta（插入+，删除-）
     * 递归更新节点及其所有子孙的 span 和 token.span
   - 复用标记: mark_reused() 递归给节点打 reused=True，便于统计和可视化

4. 【从合适边界开始重新解析】
   find_stmt_boundary() 方法:
   - 不直接用精确的 range_start/end（可能落在表达式中间）
   - 向前扫描: 直到遇到换行符或分号，确保从完整语句开头开始
   - 向后扫描: 直到遇到换行符或分号(+1包含分号)，确保覆盖完整语句结尾
   - 这样重解析的输入一定是完整的语句序列，解析结果是有效的子树

5. 【新旧树的缝合】
   拼接策略:
   - before_stmts (复用的之前语句, 已偏移)
   + reparsed (重新解析的语句/表达式节点)
   + after_stmts (复用的之后语句, 已偏移)
   = new PROGRAM children
   
   对于表达式级复用:
   - expr_before (复用的语句前缀 token/子表达式)
   + new_expr (重新解析的表达式)
   + expr_after (复用的语句后缀 token/子表达式)
   = new STMT children

6. 【增量解析对编辑器的关键意义】
   编辑器场景下用户每次按键都是局部编辑。全量解析的问题:
   - 万行级文件全量解析需 50-500ms，远超 16ms/帧 (60fps) 的交互预算
   - 语法高亮、错误提示、跳转定义、自动补全都依赖实时 AST
   - 每次全量重建 AST 会触发下游缓存失效和 UI 重绘风暴

   增量解析的核心价值:
   - 典型单次按键编辑仅影响 1-2 条语句，节点复用率 80%-99%
   - 解析复杂度从 O(n) 降到 O(k)，k 为受影响节点数
   - 未变子树的语义信息（类型、符号、绑定关系）可直接复用，无需重算
   - 是现代 IDE/编辑器的基础设施:
     * Tree-sitter (VSCode, Neovim 使用的增量解析库)
     * IntelliJ Platform 的 PSI 增量更新
     * rust-analyzer 的 salsa 查询系统与增量重解析
     * Roslyn (C#/VB) 的 SyntaxTree 增量编辑
"""
    print(explanation)


if __name__ == "__main__":
    demo()
