grammar Tisa;

program: (stateBlock | stateImport) instruction+ EOF;
stateFile: stateBlock EOF;
stateBlock: 'state' '{' bank+ '}';
stateImport: 'import' 'state' 'from' PATH;
bank: ID ':' (element ('[' UINT ']')? | 'Tile' '<' element ',' UINT ',' UINT '>' '[' UINT ']');
element: 'i8' | 'i32';
instruction
    : 'instruction' ID '(' (operand (',' operand)*)? ')' '{'
      binding* requirements (effects | 'if' comparison branch 'else' branch)
      encodingBlock? '}'
    ;
requirements: 'requires' comparison ('&&' comparison)*;
branch: '{' binding* requirements? effects '}';
binding: 'let' ID '=' indexExpr;
effects
    : 'reads' ('none' | readList=locations)
      'writes' writeList=locations
      equation+
    ;
encodingBlock: 'encoding' '{' 'format' ID 'funct' '=' UINT encodingField+ '}';
encodingField: reg=ID ('[' begin=UINT ':' end=UINT ']')? '=' (value=UINT | param=ID);
operand: ID ':' width=('u16' | 'u32' | 'u64');
comparison: indexExpr op=('<' | '<=' | '==') indexExpr;
locations: location (',' location)*;
location: ID selection?;
equation: 'ensures' ID '\'' selection? '=' expression;
selection: '[' indexExpr (':' indexExpr (',' indexExpr ':' indexExpr)?)? ']';
indexExpr: indexFactor (ops+=('+' | '-') indexFactor)*;
indexFactor: indexAtom (op=('/' | '%') divisor=UINT)?;
indexAtom
    : UINT
    | ID
    | '(' indexExpr ')'
    | 'select_eq' '(' indexExpr ',' indexExpr ',' indexExpr ',' indexExpr ')'
    ;
expression: primary ('+' primary)*;
primary
    : location
    | tileLiteral
    | 'scalar' '(' indexExpr ')'
    | op='matmul_int' '(' expression ',' expression ')'
    | op=('scale_int' | 'transpose_if') '(' expression ',' expression ')'
    | op=('pad_tile' | 'crop_tile') '(' expression ',' expression ',' expression ')'
    | op='wrap_i32' '(' expression ')'
    ;
tileLiteral: '[' row (',' row)* ']';
row: '[' integer (',' integer)* ']';
integer: '-'? UINT;

ID: [a-zA-Z_] [a-zA-Z_0-9]*;
UINT: [0-9]+ | '0' [xX] [0-9a-fA-F]+;
PATH: '"' ~["\r\n]+ '"';
WS: [ \t\r\n]+ -> skip;
