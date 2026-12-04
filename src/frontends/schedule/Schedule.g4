grammar Schedule;

file: (isaImport | hardwareImport | goalImport)* goal? schedule* EOF;
goalImport: 'import' 'goal' name=ID 'from' PATH;
hardwareImport: 'import' 'hardware' name=ID 'from' PATH;
isaImport: 'import' 'isa' name=ID 'from' PATH;
goal: 'goal' name=ID ('<' parameters+=ID (',' parameters+=ID)* '>')?
      '(' (inputs+=tensor (',' inputs+=tensor)*)? ')'
      '->' output=tensor ('on' target=ID)? (requirement | constraint | objective)*
      bodyStart='{' (result=ID '[' row=ID ',' col=ID ']' '=' expr
                   | result=ID '=' convolution
                   | 'ensure' result=ID 'within' tolerance=UINT 'of' scale=UINT '*'
                     operation=ID '(' logits=ID ('/' units=dimension)? ')') '}';
requirement: 'requires' condition ('&&' condition)*;
condition: left=scalarExpr comparison right=scalarExpr;
constraint: 'constraint' metric=ID comparison bound=scalarExpr;
objective: 'minimize' metric=ID;
comparison: '<' | '<=' | '==' | '!=' | '>=' | '>';
tensor: name=ID ':' element=('i8' | 'i32') '[' rows=scalarExpr ',' cols=scalarExpr ']';
dimension: UINT | ID;
convolution: operation=ID '(' image=ID ',' filter=ID ','
    batch=dimension ',' height=dimension ',' width=dimension ','
    kernelHeight=dimension ',' kernelWidth=dimension ','
    inGroup=dimension ',' outGroup=dimension ',' groups=dimension ','
    outHeight=dimension ',' outWidth=dimension ','
    strideHeight=dimension ',' strideWidth=dimension ','
    padTop=dimension ',' padLeft=dimension ',' padBottom=dimension ',' padRight=dimension ','
    dilationHeight=dimension ',' dilationWidth=dimension ')';

schedule: '@exact'? 'schedule' name=ID 'implements' specification=ID (('uses' | 'on') target=ID)?
          requirement* bodyStart='{' placement* item* '}';
placement: kind=('input' | 'output')
           (name=ID 'at' '$' bank=ID '[' slot=UINT ']'
           | names+=ID (',' names+=ID)* 'in' '$' bank=ID);
tileRef: '$' bank=ID '[' slot=scalarExpr ']';
item: statement | mayOverwrite;
mayOverwrite: 'may_overwrite' regions+=overwriteRegion (',' regions+=overwriteRegion)*;
overwriteRegion: name=ID | '$' bank=ID;
statement: local | invocation | loop;
local: 'let' name=ID '=' (tileRef | scalarExpr);
invocation: '>>' name=ID '(' (args+=argument (',' args+=argument)*)? ')';
argument: scalarExpr | 'address' '(' bufferName=ID (',' offset=scalarExpr)? ')';
loop: 'for' iterator=ID 'in' begin=scalarExpr '..' end=scalarExpr
      ('step' stride=scalarExpr)? '{' statement* '}';

scalarExpr: scalarProduct (ops+=('+' | '-') scalarProduct)*;
scalarProduct: scalarAtom ('*' scalarAtom)*;
scalarAtom
    : integer
    | name=ID
    | 'base' '(' tensorName=ID ')'
    | 'min' '(' left=scalarExpr ',' right=scalarExpr ')'
    | '(' scalarExpr ')'
    ;

expr: product (ops+=('+' | '-') product)*;
product: atom ('*' atom)*;
atom
    : integer
    | tensorRead
    | '(' expr ')'
    | cast=('i32' | 'wrap_i32') '(' expr ')'
    | 'sum' iterator=ID 'in' begin=dimension '..' end=dimension '{' expr '}'
    ;
tensorRead: name=ID '[' row=index ',' col=index ']';
index: ID | UINT;
integer: '-'? UINT;

ID: [a-zA-Z_] [a-zA-Z_0-9]*;
UINT: [0-9]+;
PATH: '"' ~["\r\n]+ '"';
WS: [ \t\r\n]+ -> skip;
COMMENT: '//' ~[\r\n]* -> skip;
