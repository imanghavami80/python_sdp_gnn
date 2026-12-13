/* Strict Java source declaration/AST/dependency frontend. JavaParser 3.28.2. */
import com.github.javaparser.*;
import com.github.javaparser.ast.*;
import com.github.javaparser.ast.body.*;
import com.github.javaparser.ast.comments.Comment;
import com.github.javaparser.ast.expr.*;
import com.github.javaparser.ast.type.*;
import com.github.javaparser.metamodel.PropertyMetaModel;
import com.github.javaparser.resolution.declarations.*;
import com.github.javaparser.symbolsolver.JavaSymbolSolver;
import com.github.javaparser.symbolsolver.javaparsermodel.JavaParserFacade;
import com.github.javaparser.symbolsolver.resolution.typesolvers.*;
import com.google.gson.*;
import java.nio.charset.*;
import java.nio.file.*;
import java.util.*;

public class JavaSourceAnalyzer {
    static final Gson JSON = new GsonBuilder().disableHtmlEscaping().create();
    static Map<String,Object> obj(Object... pairs) {
        Map<String,Object> result = new LinkedHashMap<>();
        for (int i=0; i<pairs.length; i+=2) result.put((String)pairs[i], pairs[i+1]);
        return result;
    }
    static String qualified(TypeDeclaration<?> d) {
        String prefix = d.findCompilationUnit().flatMap(CompilationUnit::getPackageDeclaration)
                         .map(p -> p.getNameAsString()+".").orElse("");
        List<String> parts = new ArrayList<>();
        Node cursor = d;
        while (!(cursor instanceof CompilationUnit)) {
            if (cursor instanceof TypeDeclaration) parts.add(0, ((TypeDeclaration<?>)cursor).getNameAsString());
            else if (cursor instanceof CallableDeclaration || cursor instanceof ObjectCreationExpr) return "";
            cursor = cursor.getParentNode().orElse(null);
            if (cursor == null) return "";
        }
        return prefix + String.join(".",parts);
    }
    static String binaryName(TypeDeclaration<?> d) {
        String q = qualified(d);
        if (d.getParentNode().orElse(null) instanceof TypeDeclaration) {
            TypeDeclaration<?> parent = (TypeDeclaration<?>)d.getParentNode().get();
            return binaryName(parent) + "$" + d.getNameAsString();
        }
        return q;
    }
    static String kind(TypeDeclaration<?> d) {
        if (d instanceof ClassOrInterfaceDeclaration) return ((ClassOrInterfaceDeclaration)d).isInterface()?"interface":"class";
        if (d instanceof AnnotationDeclaration) return "annotation";
        if (d instanceof EnumDeclaration) return "enum";
        return "record";
    }
    static List<Map<String,Object>> ast(Node root) {
        List<Map<String,Object>> output = new ArrayList<>();
        walk(root, null, 0, "ROOT", 0, 1, output);
        return output;
    }
    static void walk(Node n, Integer parent, int depth, String role, int index, int count,
                     List<Map<String,Object>> out) {
        if (n instanceof Comment) return;
        int id = out.size();
        String hint = n instanceof SimpleName ? ((SimpleName)n).asString() : "";
        String operator = "NONE", literal = "";
        List<String> prefix = new ArrayList<>(), postfix = new ArrayList<>();
        if (n instanceof BinaryExpr) operator = ((BinaryExpr)n).getOperator().asString();
        if (n instanceof AssignExpr) operator = ((AssignExpr)n).getOperator().asString();
        if (n instanceof InstanceOfExpr) operator = "instanceof";
        if (n instanceof UnaryExpr) {
            UnaryExpr u = (UnaryExpr)n;
            if (u.getOperator().isPostfix()) postfix.add(u.getOperator().asString());
            else prefix.add(u.getOperator().asString());
        }
        if (n instanceof LiteralExpr) literal = n.toString();
        out.add(obj("node_id",id,"node_type",n.getClass().getSimpleName(),"parent_id",parent,
                    "depth",depth,"role",role,"sibling_index",index,"sibling_count",count,
                    "text_hint",hint,"operator",operator,"literal_value",literal,"prefix",prefix,"postfix",postfix,
                    "begin_line",n.getBegin().map(p->p.line).orElse(0),"end_line",n.getEnd().map(p->p.line).orElse(0)));
        Map<Node,String> roles = new IdentityHashMap<>();
        Map<Node,Integer> indices = new IdentityHashMap<>(), counts = new IdentityHashMap<>();
        for (PropertyMetaModel property : n.getMetaModel().getAllPropertyMetaModels()) {
            if (!property.isNode()) continue;
            Object v = property.getValue(n);
            if (v instanceof Optional) v = ((Optional<?>)v).orElse(null);
            if (v instanceof Node) { roles.put((Node)v,property.getName()); indices.put((Node)v,0); counts.put((Node)v,1); }
            if (v instanceof List) {
                List<?> list=(List<?>)v;
                for(int i=0;i<list.size();i++) if(list.get(i) instanceof Node) {
                    Node child=(Node)list.get(i); roles.put(child,property.getName()); indices.put(child,i); counts.put(child,list.size());
                }
            }
        }
        for(Node child:n.getChildNodes()) walk(child,id,depth+1,roles.getOrDefault(child,"UNKNOWN"),
                indices.getOrDefault(child,0),counts.getOrDefault(child,1),out);
    }
    static class Dependencies {
        final Map<String,String> targetNames;
        final Set<String> relations = new TreeSet<>();
        // How many resolved references produced each typed relation (edge multiplicity).
        final Map<String,Integer> multiplicity = new HashMap<>();
        final List<Map<String,Object>> unresolved = new ArrayList<>();
        final Map<String,Integer> counts = new TreeMap<>();
        Dependencies(Map<String,String> targetNames) {this.targetNames=targetNames;}
        void edge(String source, String target, String type) {
            counts.merge("resolved_"+type,1,Integer::sum);
            if (targetNames.containsKey(target) && !targetNames.get(target).equals(source)) {
                String key=source+"\t"+targetNames.get(target)+"\t"+type;
                relations.add(key); multiplicity.merge(key,1,Integer::sum);
            }
        }
        void failed(String source, Node n, String type, RuntimeException ex) {
            counts.merge("unresolved_"+type,1,Integer::sum);
            String message=ex.getMessage();
            unresolved.add(obj("source_name",source,"edge_type",type,"line",n.getBegin().map(p->p.line).orElse(0),
                    "expression",n.toString().substring(0,Math.min(180,n.toString().length())),
                    "reason",ex.getClass().getSimpleName(),"detail",message==null?"":message.substring(0,Math.min(250,message.length()))));
        }
        void type(String source, Type t, String relation) {
            for (ClassOrInterfaceType ref:t.findAll(ClassOrInterfaceType.class)) {
                // Qualified type scopes (java.util in java.util.List) aren't standalone types.
                if (ref.getParentNode().orElse(null) instanceof ClassOrInterfaceType &&
                    ((ClassOrInterfaceType)ref.getParentNode().get()).getScope().orElse(null)==ref) continue;
                try {
                    var resolved=ref.resolve();
                    if(resolved.isReferenceType()) edge(source,resolved.asReferenceType().getQualifiedName(),relation);
                } catch(RuntimeException ex){failed(source,ref,relation,ex);}
            }
        }
        void scan(String source, TypeDeclaration<?> root, Set<Node> otherSamples) {
            root.walk(n -> {
                Node p=n;
                while(p!=root && p.getParentNode().isPresent()) {
                    if(otherSamples.contains(p)) return;
                    p=p.getParentNode().get();
                }
                if(n instanceof ClassOrInterfaceDeclaration) {
                    ClassOrInterfaceDeclaration c=(ClassOrInterfaceDeclaration)n;
                    for(Type t:c.getExtendedTypes()) type(source,t,"EXTENDS");
                    for(Type t:c.getImplementedTypes()) type(source,t,"IMPLEMENTS");
                } else if(n instanceof EnumDeclaration) {
                    for(Type t:((EnumDeclaration)n).getImplementedTypes()) type(source,t,"IMPLEMENTS");
                } else if(n instanceof FieldDeclaration) {
                    for(VariableDeclarator v:((FieldDeclaration)n).getVariables()) type(source,v.getType(),"FIELD_TYPE");
                } else if(n instanceof Parameter) type(source,((Parameter)n).getType(),"PARAMETER_TYPE");
                else if(n instanceof MethodDeclaration) type(source,((MethodDeclaration)n).getType(),"RETURN_TYPE");
                else if(n instanceof ObjectCreationExpr) {
                    try {edge(source,((ObjectCreationExpr)n).resolve().declaringType().getQualifiedName(),"OBJECT_CREATION");}
                    catch(RuntimeException ex){failed(source,n,"OBJECT_CREATION",ex);}
                } else if(n instanceof MethodCallExpr) {
                    try {edge(source,((MethodCallExpr)n).resolve().declaringType().getQualifiedName(),"METHOD_CALL");}
                    catch(RuntimeException ex){failed(source,n,"METHOD_CALL",ex);}
                }
            });
        }
    }
    /* JavaParser's symbol solver keeps a classic or enhanced for-loop variable visible
     * after the loop, so a later use of a same-named field or outer variable resolves
     * to the loop variable's type. Before solving, give every loop variable a unique
     * name inside its own loop. Runs after the AST records are built, so only
     * dependency resolution sees the new names. */
    static int loopVariables = 0;
    static void isolateLoopVariables(CompilationUnit cu) {
        for (var loop : cu.findAll(com.github.javaparser.ast.stmt.ForStmt.class))
            for (Expression init : loop.getInitialization())
                if (init instanceof VariableDeclarationExpr)
                    for (VariableDeclarator v : ((VariableDeclarationExpr)init).getVariables())
                        renameInLoop(loop, v, null);
        for (var loop : cu.findAll(com.github.javaparser.ast.stmt.ForEachStmt.class))
            for (VariableDeclarator v : loop.getVariable().getVariables())
                renameInLoop(loop, v, loop.getIterable());
    }
    static void renameInLoop(Node loop, VariableDeclarator variable, Node outsideScope) {
        String old = variable.getNameAsString(), fresh = old + "$loop" + (loopVariables++);
        for (NameExpr use : loop.findAll(NameExpr.class)) {
            if (!use.getNameAsString().equals(old) || redeclaredBetween(use, loop, old, outsideScope)) continue;
            use.setName(fresh);
        }
        variable.setName(fresh);
    }
    /* True when the use is in the for-each iterable (outer scope) or inside a nested
     * class body that declares its own field, parameter or variable with this name. */
    static boolean redeclaredBetween(Node use, Node loop, String name, Node outsideScope) {
        for (Node p = use; p != loop && p != null; p = p.getParentNode().orElse(null)) {
            if (p == outsideScope) return true;
            boolean classBody = p instanceof TypeDeclaration ||
                (p instanceof ObjectCreationExpr && ((ObjectCreationExpr)p).getAnonymousClassBody().isPresent());
            if (classBody) {
                for (VariableDeclarator v : p.findAll(VariableDeclarator.class)) if (v.getNameAsString().equals(name)) return true;
                for (Parameter q : p.findAll(Parameter.class)) if (q.getNameAsString().equals(name)) return true;
            }
        }
        return false;
    }
    public static void main(String[] args) throws Exception {
        JsonObject request=JsonParser.parseString(Files.readString(Paths.get(args[0]))).getAsJsonObject();
        var level=ParserConfiguration.LanguageLevel.valueOf(request.get("language_level").getAsString());
        ParserConfiguration config=new ParserConfiguration().setLanguageLevel(level).setStoreTokens(true)
            .setAttributeComments(false).setPreprocessUnicodeEscapes(true);
        // JavaParser represents `super.field` with a present but empty type-argument
        // list. Legacy validators incorrectly interpret that metadata as generics.
        // Remove only the empty list; source text, real type arguments and validation stay intact.
        config.getProcessors().add(0,()->new Processor() {
            public void postProcess(ParseResult<? extends Node> r, ParserConfiguration c) {
                r.getResult().ifPresent(n->n.findAll(FieldAccessExpr.class).forEach(f->{
                    if(f.getTypeArguments().isPresent() && f.getTypeArguments().get().isEmpty()) f.removeTypeArguments();
                }));
            }
        });
        JavaParser parser=new JavaParser(config);
        List<Map<String,Object>> files=new ArrayList<>(), declarations=new ArrayList<>();
        Map<String,List<TypeDeclaration<?>>> byName=new TreeMap<>();
        List<CompilationUnit> units=new ArrayList<>();
        for(JsonElement item:request.getAsJsonArray("sources")) {
            JsonObject s=item.getAsJsonObject();
            String path=s.get("path").getAsString();
            config.setLanguageLevel(ParserConfiguration.LanguageLevel.valueOf(s.get("language_level").getAsString()));
            String code=Files.readString(Paths.get(path),Charset.forName(s.get("encoding").getAsString()));
            if(code.startsWith("\ufeff")) code=code.substring(1);
            ParseResult<CompilationUnit> parsed=parser.parse(code);
            List<String> problems=new ArrayList<>();
            for(Problem problem:parsed.getProblems()) problems.add(problem.toString());
            boolean ok=parsed.isSuccessful() && parsed.getResult().isPresent() &&
                parsed.getResult().get().findAll(com.github.javaparser.ast.stmt.UnparsableStmt.class).isEmpty();
            files.add(obj("path",path,"source_sha256",s.get("sha256").getAsString(),
                "encoding",s.get("encoding").getAsString(),"language_level",config.getLanguageLevel().name(),"parse_ok",ok,"problems",problems));
            if(!ok) continue;
            CompilationUnit cu=parsed.getResult().get();cu.setStorage(Paths.get(path)); units.add(cu);
            for(TypeDeclaration<?> d:cu.findAll(TypeDeclaration.class)) {
                String name=qualified(d); if(name.isEmpty()) continue;
                byName.computeIfAbsent(name,k->new ArrayList<>()).add(d);
                List<String> methods=new ArrayList<>(), concreteMethods=new ArrayList<>(), fields=new ArrayList<>();
                for(BodyDeclaration<?> member:d.getMembers()) {
                    if(member instanceof MethodDeclaration) {
                        MethodDeclaration m=(MethodDeclaration)member;String key=m.getNameAsString()+"/"+m.getParameters().size();
                        methods.add(key);if(m.getBody().isPresent()) concreteMethods.add(key);
                    } else if(member instanceof ConstructorDeclaration) {
                        String key="<init>/"+((ConstructorDeclaration)member).getParameters().size();methods.add(key);concreteMethods.add(key);
                    }
                    else if(member instanceof FieldDeclaration) for(VariableDeclarator v:((FieldDeclaration)member).getVariables()) fields.add(v.getNameAsString());
                }
                declarations.add(obj("name",name,"binary_name",binaryName(d),"source_path",path,
                    "kind",kind(d),"method_keys",methods,"concrete_method_keys",concreteMethods,"field_names",fields,
                    "begin_line",d.getBegin().map(p->p.line).orElse(0),"end_line",d.getEnd().map(p->p.line).orElse(0)));
            }
        }
        Map<String,TypeDeclaration<?>> selected=new TreeMap<>();
        for(JsonElement name:request.getAsJsonArray("names")) {
            String n=name.getAsString();List<TypeDeclaration<?>> candidates=byName.get(n);
            if(candidates==null) candidates=byName.get(n.replace('$','.'));
            if(candidates!=null && candidates.size()==1) selected.put(n,candidates.get(0));
        }
        List<Map<String,Object>> graphs=new ArrayList<>();
        for(var e:selected.entrySet()) graphs.add(obj("name",e.getKey(),"nodes",ast(e.getValue())));
        Dependencies deps=new Dependencies(new HashMap<>());
        List<Map<String,Object>> jarProblems=new ArrayList<>();
        if(request.get("dependencies").getAsBoolean()) {
            CombinedTypeSolver solver=new CombinedTypeSolver();
            MemoryTypeSolver memory=new MemoryTypeSolver();solver.add(memory);
            solver.add(new ReflectionTypeSolver(true));
            for(JsonElement jar:request.getAsJsonArray("jars")) {
                try {solver.add(new JarTypeSolver(jar.getAsString()));}
                catch(Exception ex){jarProblems.add(obj("jar",jar.getAsString(),"error",ex.toString()));}
            }
            JavaSymbolSolver symbols=new JavaSymbolSolver(solver);
            for(CompilationUnit cu:units) {isolateLoopVariables(cu); symbols.inject(cu);}
            JavaParserFacade facade=JavaParserFacade.get(solver);
            for(var e:byName.entrySet()) if(e.getValue().size()==1)
                memory.addDeclaration(e.getKey(),facade.getTypeDeclaration(e.getValue().get(0)));
            Map<Node,String> sampleNames=new IdentityHashMap<>();
            for(var e:selected.entrySet()) sampleNames.put(e.getValue(),e.getKey());
            for(var e:byName.entrySet()) if(e.getValue().size()==1) {
                Node cursor=e.getValue().get(0);
                while(cursor!=null && !sampleNames.containsKey(cursor)) cursor=cursor.getParentNode().orElse(null);
                if(cursor!=null) deps.targetNames.put(e.getKey(),sampleNames.get(cursor));
            }
            // Member types belong to their closest labeled enclosing class.
            Set<Node> samples=Collections.newSetFromMap(new IdentityHashMap<>());samples.addAll(selected.values());
            for(var e:selected.entrySet()) deps.scan(e.getKey(),e.getValue(),samples);
        }
        List<Map<String,Object>> edges=new ArrayList<>();
        for(String relation:deps.relations) {String[] p=relation.split("\t");edges.add(obj("source_name",p[0],"target_name",p[1],"edge_type",p[2],
            "count",deps.multiplicity.get(relation)));}
        Map<String,Object> result=obj("backend","javaparser-3.28.2","language_level",level.name(),"files",files,
            "declarations",declarations,"graphs",graphs,"edges",edges,"unresolved_dependencies",deps.unresolved,
            "resolution_counts",deps.counts,"jar_problems",jarProblems);
        Path destination=Paths.get(args[1]);
        Path temporary=Paths.get(args[1]+".part");
        try(var writer=Files.newBufferedWriter(temporary,StandardCharsets.UTF_8)){JSON.toJson(result,writer);}
        Files.move(temporary,destination,StandardCopyOption.REPLACE_EXISTING);
    }
}
