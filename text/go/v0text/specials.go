package v0text

// The special tokens and the pieces of the chat format; generated from training/chatml.py.

// BEGIN GENERATED specials (text/gen_specials.py from training/chatml.py, do not edit)
const (
	Endoftext        = 0
	ImStart          = 1
	ImEnd            = 2
	ObjectRefStart   = 3
	ObjectRefEnd     = 4
	BoxStart         = 5
	BoxEnd           = 6
	QuadStart        = 7
	QuadEnd          = 8
	VisionStart      = 9
	VisionEnd        = 10
	VisionPad        = 11
	ImagePad         = 12
	VideoPad         = 13
	ToolCall         = 14
	EndToolCall      = 15
	FimPrefix        = 16
	FimMiddle        = 17
	FimSuffix        = 18
	FimPad           = 19
	RepoName         = 20
	FileSep          = 21
	ToolResponse     = 22
	EndToolResponse  = 23
	Think            = 24
	EndThink         = 25
	AudioStart       = 26
	AudioEnd         = 27
	TtsPad           = 28
	TtsTextBos       = 29
	TtsTextEod       = 30
	TtsTextBosSingle = 31
	AudioPad         = 32
	Specials         = 33

	// the names Qwen4 gives them
	PAD = Endoftext
	EOS = ImEnd
)

const (
	RoleSystem    = 0
	RoleUser      = 1
	RoleAssistant = 2
	RoleTool      = 3
)

const (
	EffortXhigh = 0
	EffortHigh  = 1
	EffortLow   = 2
	EffortOff   = 3
)

const (
	fmtSystem       = "system\nReasoning effort is set to "
	fmtAssistant    = "assistant\n"
	fmtTool         = "tool\n"
	fmtNewline      = "\n"
	fmtToolsHead    = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
	fmtToolsMid     = "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
	fmtToolsExample = "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"
)

var efforts = []string{"xhigh", "high", "low", "off"}

// DefaultBanned is every special token a model may not emit: all but <|im_end|>, <|endoftext|>, <think>, </think>, <tool_call> and </tool_call>.
var DefaultBanned = []int32{1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 26, 27, 28, 29, 30, 31, 32}

// END GENERATED specials
