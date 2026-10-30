"""Fixed, compact AST syntax schema shared by extraction and the encoder."""

import inspect
import javalang.tree as tree
from javalang.ast import Node

NODE_TYPES = sorted(name for name, cls in vars(tree).items()
                    if inspect.isclass(cls) and issubclass(cls, Node) and cls is not Node)
ROLES = ["ROOT", "UNKNOWN"] + sorted({attr for name in NODE_TYPES
                                       for attr in getattr(tree, name).attrs})
# Native JavaParser 3.28.2 syntax; legacy names remain readable for older graphs.
JAVA_NODE_TYPES = """AnnotationDeclaration AnnotationExpr AnnotationMemberDeclaration ArrayAccessExpr ArrayCreationExpr ArrayCreationLevel ArrayInitializerExpr ArrayType AssertStmt AssignExpr BinaryExpr BlockComment BlockStmt BodyDeclaration BooleanLiteralExpr BreakStmt CallableDeclaration CastExpr CatchClause CharLiteralExpr ClassExpr ClassOrInterfaceDeclaration ClassOrInterfaceType Comment CompactConstructorDeclaration CompilationUnit ComponentPatternExpr ConditionalExpr ConstructorDeclaration ContinueStmt DoStmt DoubleLiteralExpr EmptyStmt EnclosedExpr EnumConstantDeclaration EnumDeclaration ExplicitConstructorInvocationStmt Expression ExpressionStmt FieldAccessExpr FieldDeclaration ForEachStmt ForStmt IfStmt ImportDeclaration InitializerDeclaration InstanceOfExpr IntegerLiteralExpr IntersectionType JavadocComment LabeledStmt LambdaExpr LineComment LiteralExpr LiteralStringValueExpr LocalClassDeclarationStmt LocalRecordDeclarationStmt LongLiteralExpr MarkdownComment MarkerAnnotationExpr MatchAllPatternExpr MemberValuePair MethodCallExpr MethodDeclaration MethodReferenceExpr Modifier ModuleDeclaration ModuleDirective ModuleExportsDirective ModuleOpensDirective ModuleProvidesDirective ModuleRequiresDirective ModuleUsesDirective Name NameExpr Node NormalAnnotationExpr NullLiteralExpr ObjectCreationExpr PackageDeclaration Parameter PatternExpr PrimitiveType ReceiverParameter RecordDeclaration RecordPatternExpr ReferenceType ReturnStmt SimpleName SingleMemberAnnotationExpr Statement StringLiteralExpr SuperExpr SwitchEntry SwitchExpr SwitchStmt SynchronizedStmt TextBlockLiteralExpr ThisExpr ThrowStmt TraditionalJavadocComment TryStmt Type TypeDeclaration TypeExpr TypeParameter TypePatternExpr UnaryExpr UnionType UnknownType UnparsableStmt VarType VariableDeclarationExpr VariableDeclarator VoidType WhileStmt WildcardType YieldStmt""".split()
JAVA_ROLES = """annotations anonymousClassBody arguments body catchClauses check classBody classDeclaration comment compare componentType condition defaultValue dimension directives elementType elements elseExpr elseStmt entries expression extendedType extendedTypes finallyBlock guard implementedTypes imports index initialization initializer inner iterable label labels left levels memberValue members message modifiers module moduleNames name packageDeclaration pairs parameter parameters pattern patternList permittedTypes qualifier receiverParameter recordDeclaration resources right scope selector statement statements superType target thenExpr thenStmt thrownExceptions tryBlock type typeArguments typeBound typeName typeParameters types update value values varArgsAnnotations variable variables with""".split()
NODE_TYPES = sorted(set(NODE_TYPES) | set(JAVA_NODE_TYPES))
ROLES = ["ROOT", "UNKNOWN"] + sorted((set(ROLES) | set(JAVA_ROLES)) - {"ROOT", "UNKNOWN"})
OPERATORS = ["NONE", "UNKNOWN", "=", "+", "-", "*", "/", "%", "==", "!=",
             "<", "<=", ">", ">=", "&&", "||", "&", "|", "^", "<<", ">>", ">>>",
             "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", ">>>=",
             "instanceof"]
LITERALS = ["NONE", "NULL", "BOOLEAN", "ZERO", "ONE", "INTEGER", "FLOAT",
            "STRING", "CHAR", "UNKNOWN"]
UNARY = ["+", "-", "!", "~", "++", "--"]
# depth, degree, identifier flag, three categorical IDs, two order values,
# then prefix and postfix counts for the six unary operators.
FEATURE_DIM = 8 + 2 * len(UNARY)
FEATURE_NAMES = ["depth", "out_degree", "has_identifier", "operator_id", "literal_id",
                 "child_role_id", "log_sibling_index", "relative_sibling_index"] + [
    f"{side}_{op}_log_count" for side in ("prefix", "postfix") for op in UNARY
]
CATEGORY_SIZES = (len(OPERATORS), len(LITERALS), len(ROLES))


def literal_category(value: str) -> str:
    if value == "null":
        return "NULL"
    if value in {"true", "false"}:
        return "BOOLEAN"
    if value.startswith('"'):
        return "STRING"
    if value.startswith("'"):
        return "CHAR"
    text = value.replace("_", "").lower()
    # Hex digits e/f/d are not decimal exponent/suffix markers.
    if "." in text or ("p" in text if text.startswith("0x") else any(c in text for c in "efd")):
        return "FLOAT"
    try:
        text = text.removesuffix("l")
        base = 16 if text.startswith("0x") else 2 if text.startswith("0b") else 8 if len(text) > 1 and text.startswith("0") else 10
        number = int(text, base)
        return "ZERO" if number == 0 else "ONE" if number == 1 else "INTEGER"
    except ValueError:
        return "UNKNOWN"
