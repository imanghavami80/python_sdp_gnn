"""Fixed, compact AST syntax schema shared by extraction and the encoder.

NODE_TYPES and ROLES are frozen lists. They are the union of the native JavaParser 3.28.2
names and the names of the retired javalang parser. The legacy names are kept only
so that vocabulary IDs, and therefore trained models, stay unchanged.
"""

NODE_TYPES = """
Annotation AnnotationDeclaration AnnotationExpr AnnotationMemberDeclaration AnnotationMethod
ArrayAccessExpr ArrayCreationExpr ArrayCreationLevel ArrayCreator ArrayInitializer
ArrayInitializerExpr ArraySelector ArrayType AssertStatement AssertStmt AssignExpr Assignment
BasicType BinaryExpr BinaryOperation BlockComment BlockStatement BlockStmt BodyDeclaration
BooleanLiteralExpr BreakStatement BreakStmt CallableDeclaration Cast CastExpr CatchClause
CatchClauseParameter CharLiteralExpr ClassCreator ClassDeclaration ClassExpr
ClassOrInterfaceDeclaration ClassOrInterfaceType ClassReference Comment
CompactConstructorDeclaration CompilationUnit ComponentPatternExpr ConditionalExpr
ConstantDeclaration ConstructorDeclaration ContinueStatement ContinueStmt Creator Declaration
DoStatement DoStmt Documented DoubleLiteralExpr ElementArrayValue ElementValuePair EmptyStmt
EnclosedExpr EnhancedForControl EnumBody EnumConstantDeclaration EnumDeclaration
ExplicitConstructorInvocation ExplicitConstructorInvocationStmt Expression ExpressionStmt
FieldAccessExpr FieldDeclaration ForControl ForEachStmt ForStatement ForStmt FormalParameter
IfStatement IfStmt Import ImportDeclaration InferredFormalParameter InitializerDeclaration
InnerClassCreator InstanceOfExpr IntegerLiteralExpr InterfaceDeclaration IntersectionType
Invocation JavadocComment LabeledStmt LambdaExpr LambdaExpression LineComment Literal
LiteralExpr LiteralStringValueExpr LocalClassDeclarationStmt LocalRecordDeclarationStmt
LocalVariableDeclaration LongLiteralExpr MarkdownComment MarkerAnnotationExpr
MatchAllPatternExpr Member MemberReference MemberValuePair MethodCallExpr MethodDeclaration
MethodInvocation MethodReference MethodReferenceExpr Modifier ModuleDeclaration ModuleDirective
ModuleExportsDirective ModuleOpensDirective ModuleProvidesDirective ModuleRequiresDirective
ModuleUsesDirective Name NameExpr Node NormalAnnotationExpr NullLiteralExpr ObjectCreationExpr
PackageDeclaration Parameter PatternExpr Primary PrimitiveType ReceiverParameter
RecordDeclaration RecordPatternExpr ReferenceType ReturnStatement ReturnStmt SimpleName
SingleMemberAnnotationExpr Statement StatementExpression StringLiteralExpr
SuperConstructorInvocation SuperExpr SuperMemberReference SuperMethodInvocation SwitchEntry
SwitchExpr SwitchStatement SwitchStatementCase SwitchStmt SynchronizedStatement SynchronizedStmt
TernaryExpression TextBlockLiteralExpr This ThisExpr ThrowStatement ThrowStmt
TraditionalJavadocComment TryResource TryStatement TryStmt Type TypeArgument TypeDeclaration
TypeExpr TypeParameter TypePatternExpr UnaryExpr UnionType UnknownType UnparsableStmt VarType
VariableDeclaration VariableDeclarationExpr VariableDeclarator VoidClassReference VoidType
WhileStatement WhileStmt WildcardType YieldStmt
""".split()
ROLES = """
ROOT UNKNOWN annotations anonymousClassBody arguments block body case cases catchClauses catches
check classBody classDeclaration comment compare componentType condition constants
constructor_type_arguments control declarations declarators default defaultValue dimension
dimensions directives documentation element elementType elements elseExpr elseStmt
else_statement entries expression expressionl extendedType extendedTypes extends finallyBlock
finally_block goto guard if_false if_true implementedTypes implements imports index init
initialization initializer initializers inner iterable label labels left levels lock member
memberValue members message method modifiers module moduleNames name operandl operandr operator
package packageDeclaration pairs parameter parameters path pattern patternList pattern_type
permittedTypes postfix_operators prefix_operators qualifier receiverParameter recordDeclaration
resources return_type right scope selector selectors statement statements static sub_type
superType target thenExpr thenStmt then_statement thrownExceptions throws tryBlock type
typeArguments typeBound typeName typeParameters type_arguments type_parameters types update
value values var varArgsAnnotations varargs variable variables wildcard with
""".split()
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
