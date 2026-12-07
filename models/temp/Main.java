import java.util.Deque;
import java.util.LinkedList;

class Main {
    public int calculate(String s) {
        // 遇到*/把他们变成数字
        // 最后统一处理+-
        
        // 遇到符号开始处理前一轮数字

        // " 3+5 / 2 "

        int n = s.length();
        int num = 0;
        int preSign = '+';
        Deque<Integer> stack = new LinkedList<>(); // 看一下语法
        for (int i=0; i<n;i++) {
            char c = s.charAt(i);
            if (Character.isDigit(c)) {
                num = 10*num+(c-'0');
            }else if (c==' ') {
                continue;
            } else {
                // 符号 （当遇到符合 则停下来 开始清算该符号之前的数字）
                // 看的是preSign
                if (preSign=='+') {
                    stack.push(num);
                } else if (preSign=='-') {
                    stack.push(-1*num);
                } else if (preSign=='*') {
                    stack.push(stack.pop()*num);
                }else if (preSign=='/') {
                    stack.push(stack.pop()/num);
                }
                preSign = c;
            }
        }
        // 计算结果 （全加起来就行了）
        int res = 0;
        while (!stack.isEmpty()) {
            res += stack.pop();
        }

        return res;
        
    }

    
}