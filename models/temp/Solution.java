class Solution {
    public int findPeakElement(int[] nums) {
        int n = nums.length;
        int l=0,r=n-1;
        while (l<r) {
            int mid = (l+r)/2;
            if (nums[mid]<nums[mid+1]) {
                // 右为负无穷 至少mid+1为峰值
                l=mid+1;
            } else if (nums[mid]>nums[mid+1]) {
                // 左为负无穷 至少mid为峰值
                r=mid;
            }
        }
        return l;
    }
}