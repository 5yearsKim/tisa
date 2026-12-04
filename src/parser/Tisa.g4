grammar Tisa;

program
    : (stateImport* 'isa' name=ID withState='with' 'state' '{' instructionBody '}'
      | 'isa' name=ID '{' isaBody '}'
      | isaBody) EOF
    ;
isaBody: (stateBlock | stateImport) instructionBody;
stateFile: stateBlock EOF;
instructionFile: instructionBody EOF;
instructionBody: instructionImport+ instructionDefinition* | instructionDefinition+;
stateBlock: 'state' '{' bank+ '}';
stateImport: 'import' 'state' 'from' PATH;
instructionImport: 'import' kind=ID 'from' PATH;
bank: ID ':' (element ('[' UINT ']')? | 'Tile' '<' element ',' UINT ',' UINT '>' '[' UINT ']');
element: 'i8' | 'i32';
instructionDefinition: instruction | instructionVariant;
instructionVariant
    : 'instruction' name=ID '=' base=ID 'with' local=ID '=' value=UINT
      ',' 'funct' '=' function=UINT
    ;
instruction
    : 'instruction' ID '(' (operand (',' operand)*)? ')' '{'
      binding* helperDefinition* requirements (effects | 'if' comparison branch 'else' branch)
      encodingBlock? '}'
    ;
requirements: 'requires' comparison ('&&' comparison)*;
branch: '{' binding* requirements? effects '}';
binding: 'let' ID '=' indexExpr;
helperDefinition: 'def' ID '(' (param+=ID (',' param+=ID)*)? ')' '{' binding* expression '}';
effects
    : 'reads' ('none' | readList=locations)
      'writes' ('none' | upperBound='within'? writeList=locations statement+)
    ;
statement: equation | 'for' loopRange '{' binding* statement+ '}';
loopRange: ID 'in' indexExpr ':' indexExpr 'limit' UINT;
encodingBlock: 'encoding' '{' 'format' ID 'funct' '=' UINT encodingField+ '}';
encodingField: reg=ID ('[' begin=UINT ':' end=UINT ']')? '=' (value=UINT | param=ID);
operand: ID ':' width=('u16' | 'u32' | 'u64');
comparison: indexExpr op=('<' | '<=' | '==') indexExpr;
locations: location (',' location)*;
location: '$' ID selection?;
equation: 'ensures' '$' ID '\'' selection? '=' expression;
selection
    : '[' indexExpr (':' indexExpr (',' indexExpr ':' indexExpr)?)? ']'
    | '[' grid='grid' '(' indexExpr ',' indexExpr ',' indexExpr ',' indexExpr ')' ']'
    ;
indexExpr: indexFactor (ops+=('+' | '-') indexFactor)*;
indexFactor: base=indexAtom (op=('/' | '%') divisor=UINT | '*' factor=indexAtom)?;
indexAtom
    : UINT
    | name=ID
    | '$' registerName=ID ('[' registerIndex=indexExpr ']')?
    | '(' indexExpr ')'
    | 'floor_div' '(' indexExpr ',' indexExpr ')'
    | 'select_eq' '(' indexExpr ',' indexExpr ',' indexExpr ',' indexExpr ')'
    ;
expression: primary ('+' primary)*;
primary
    : location
    | tileLiteral
    | 'scalar' '(' indexExpr ')'
    | op='matmul_int' '(' expression ',' expression ')'
    | op=('scale_int' | 'transpose_if') '(' expression ',' expression ')'
    | op=('pad_tile' | 'crop_tile' | 'clamp_int') '(' expression ',' expression ',' expression ')'
    | op='wrap_i32' '(' expression ')'
    | reduction=('sum' | 'max') loopRange '{' binding* expression '}'
    | guardedExpression
    | name=ID '(' (indexExpr (',' indexExpr)*)? ')'
    ;
guardedExpression: 'if' comparison ('&&' comparison)* '{' expression '}' 'else' '{' expression '}';
tileLiteral: '[' row (',' row)* ']';
row: '[' integer (',' integer)* ']';
integer: '-'? UINT;

ID: [a-zA-Z_] [a-zA-Z_0-9]*;
UINT: [0-9]+ | '0' [xX] [0-9a-fA-F]+;
PATH: '"' ~["\r\n]+ '"';
WS: [ \t\r\n]+ -> skip;
